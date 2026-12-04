import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-statistics-bindings-Du05cp3H.js";import{t as n}from"./spatial-weights-suppression-Oeo1DgCV.js";import{d as r,l as i,o as a}from"./spatial-weights-loss-CW3ZOBX8.js";import{i as o}from"./weights-construction-snapshot-BSTQgOz3.js";import{d as s,n as c}from"./construction-snapshot-DoJVhTks.js";import{i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as d,r as f,t as p}from"./load-balanced-for-each-CnGbwNEl.js";import{D as m,_ as h,j as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as v,t as y}from"./float32-values-tgmhwQkW.js";import{a as b,c as x,n as S,t as C}from"./gpu-chunked-spatial-weights-CffV9fvY.js";var w=`GPUSpatialLag`,T=16777215,E=4294967295,D=`
const LAG_SCALE_CANDIDATE: u32 = 0x40000000u;
const LAG_TINY_TERM: u32 = 0x80000000u;

fn getLagExponentBin(exponent: i32) -> u32 {
  return 1u << (6u + u32((exponent + 300i) / 24i));
}

fn getLagMagnitude(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}

fn getLagFiniteNonzero(value: f32) -> bool {
  let magnitude = getLagMagnitude(value);
  return magnitude > 0u && magnitude < 0x7f800000u;
}
`,O=`
fn getLagScaleShift(state: u32, unscaled: f32) -> i32 {
  let bins = (state & 0x3fffffffu) >> 6u;
  if (bins == 0u) { return 0i; }
  let magnitude = getLagMagnitude(unscaled);
  let sumHeadroom = i32(state & 63u);
  let maximumExponent = i32(31u - countLeadingZeros(bins)) * 24i - 277i;
  let safeShift = 127i - maximumExponent - sumHeadroom;
  if (magnitude >= 0x7f800000u) {
    return min(-1i, safeShift);
  }
  if (magnitude < 0x00800000u && (state & LAG_TINY_TERM) != 0u) {
    let minimumExponent = i32(countTrailingZeros(bins)) * 24i - 300i;
    // Scale tiny products up only. A row with large cancelling terms can still have a
    // meaningful ordinary sum, even when its full exponent range cannot fit in one f32 sum.
    return max(0i, min(safeShift, -124i - minimumExponent));
  }
  return 0i;
}
`,k=class{id;props;lossSources;constructor(t){let n=c(t,[`id`,`values`,`columnCount`,`weights`,`mask`,`normalize`,`output`,`status`]),a=Object.freeze({...n,weights:o(n.weights),status:n.status&&c(n.status,[`overflow`,`candidateOverflow`])}),s=a.id??`spatial-lag`;this.id=s,this.props=a;let u=x(s,a.weights);r(s,a.weights),this.lossSources=i([a.weights],s);let d=v(a.values,`${s} values`);g(a.output,[`float32`],`${s} output`);let p=j(a);for(let[e,t]of Object.entries(p))t&&(g(t,[`uint32`],`${s} status.${e}`),h(s,`status.${e} length`,t.length,1,1));let m=a.columnCount??1;h(s,`columnCount`,m);for(let e of C(a.weights))h(s,`columnCount * merge steps (SPATIAL_LAG_MAXIMUM_MERGE_STEPS)`,m*(e.rowCount+e.weights.neighbors.length),1,E),h(s,`load-balanced workgroups (SPATIAL_LAG_MAXIMUM_WORKGROUP_COUNT)`,m*f(e.rowCount,e.weights.neighbors.length),1,T);if(e(s,d>0&&d%m===0,`values length must be a positive multiple of columnCount`),e(s,a.output.length===u*m,`output length must equal rows * columnCount`),a.mask){let t=d/m;e(s,t===u,`mask requires square weights`),g(a.mask,[`uint32`],`${s} mask`),h(s,`mask length`,a.mask.length,t,t)}_(s,[a.output,...Object.values(p)],[a.values,a.mask,...b(a.weights),...[a.weights,...S(a.weights).map(e=>e.weights)].flatMap(e=>Object.values(e.status??{}))]),l(s,{output:a.output,...p},{separateDispatches:!0})}getValueRowCount(){return this.props.values.length/(this.props.columnCount??1)}getCommandNodes(e){let r=j(this.props);t(e,this.id,{...this.props,status:r},{"row scratch":this.props.output.length*4,"load-balanced carry scratch":Math.max(...C(this.props.weights).map(e=>f(e.rowCount,e.weights.neighbors.length)*(this.props.columnCount??1)*2*4))});let{id:i,props:o}=this,{mask:s,output:c}=o,l=o.columnCount??1;m(i,e,[o.values,s,c,...Object.values(r),...b(o.weights)]);let u=[`overflow`,`candidateOverflow`].flatMap(t=>r[t]?a(e,`${i}-status-${t}`,this.lossSources[t],r[t]):[]);return[...C(o.weights).flatMap(t=>this.getPackedLagNodes(e,i+t.idSuffix,t.weights,t.rowStart,t.isWhole?c:e.createDataView(c.buffer,{format:`float32`,length:t.rowCount*l,byteOffset:c.byteOffset+t.rowStart*l*4}))),...n(e,i,w,o.weights,{output:c}),...u]}getPackedLagNodes(e,t,n,r,i){let{props:a}=this,{mask:o}=a,c=a.columnCount??1,l=n.offsets.length-1,f=this.getValueRowCount(),p=y(e,`${t}-values`,a.values),m=`let neighbor = neighbors[neighborsOffset + item];
  if (!(${o?`mask[maskOffset + ${r}u + row] != 0u`:`true`}) || neighbor >= ${f}u || !(${o?`mask[maskOffset + neighbor] != 0u`:`true`}))`,h=[{name:`neighbors`,view:n.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights,type:`f32`,access:`read`},...o?[{name:`mask`,view:o,type:`u32`,access:`read`}]:[]],g={name:`values`,view:p.view,type:`f32`,access:`read`},_={operation:w,offsets:n.offsets,itemCapacity:n.neighbors.length,accumulatorType:`f32`},v=(n,r)=>d(e,{..._,id:`${t}-${r?`scaled-lag`:`lag`}`,variant:r?`scaled-normalized`:a.normalize?`normalized`:`sum`,laneCount:c,output:n,bindings:[...h,g,...r?[r]:[]],declarations:`${r?D:``}
const COLUMNS: u32 = ${c}u;
fn getLoadBalancedContribution(row: u32, item: u32, lane: u32) -> f32 {
  ${r?`let shift = bitcast<i32>(lagBins[lagBinsOffset + row * COLUMNS + lane]);
  if (shift == 0i) { return 0.0; }`:``}
  ${m} { return 0.0; }
  let weight = weights[weightsOffset + item];
  let value = values[valuesOffset + neighbor * COLUMNS + lane];
  ${r?`if (getLagFiniteNonzero(weight) && getLagFiniteNonzero(value)) {
    let weightParts = frexp(weight);
    let valueParts = frexp(value);
    return ldexp(weightParts.fract * valueParts.fract, weightParts.exp + valueParts.exp + shift);
  }`:``}
  return weight * value;
}`}),b=[...p.nodes,...v(i)];if(!a.normalize)return b;let x=(n,r)=>d(e,{..._,id:`${t}-${r?`scaled-weights`:`weights`}`,output:n,bindings:[...h,...r?[r]:[]],declarations:`${r?D:``}
fn getLoadBalancedContribution(row: u32, item: u32, lane: u32) -> f32 {
  ${r?`let shift = bitcast<i32>(weightBins[weightBinsOffset + row]);
  if (shift == 0i) { return 0.0; }`:``}
  ${m} { return 0.0; }
  let weight = weights[weightsOffset + item];
  ${r?`if (getLagFiniteNonzero(weight)) {
    let parts = frexp(weight);
    return ldexp(parts.fract, parts.exp + shift);
  }`:``}
  return weight;
}`}),S=s(e,`${t}-weight-sums`,`float32`,l),C={name:`weightSums`,view:S,type:`f32`,access:`read`},T={name:`lag`,view:i,type:`f32`,access:`read`},E=A(e,t,n,c,[...h,g],T,C,m),k=s(e,`${t}-scaled-lag-sums`,`float32`,i.length),j=s(e,`${t}-scaled-weight-sums`,`float32`,l);return b.push(...x(S),...E.nodes,u(e,{id:`${t}-select-normalization-shifts`,operation:w,bindings:[{...E.lag,access:`read_write`},{...E.weights,access:`read_write`},C,T],invocationCount:i.length,declarations:`${D}${O}`,body:`let lagIndex = lagBinsOffset + index;
  lagBins[lagIndex] = bitcast<u32>(getLagScaleShift(lagBins[lagIndex], lag[lagOffset + index]));
  if (index % ${c}u == 0u) {
    let row = index / ${c}u;
    let weightIndex = weightBinsOffset + row;
    weightBins[weightIndex] = bitcast<u32>(getLagScaleShift(weightBins[weightIndex], weightSums[weightSumsOffset + row]));
  }`}),...v(k,E.lag),...x(j,E.weights),u(e,{id:`${t}-normalize`,operation:w,variant:`normalize`,bindings:[E.lag,E.weights,C,{name:`scaledLag`,view:k,type:`f32`,access:`read`},{name:`scaledWeights`,view:j,type:`f32`,access:`read`},{name:`output`,view:i,type:`f32`,access:`read_write`}],invocationCount:i.length,declarations:D,body:`let row = index / ${c}u;
  let lagShift = bitcast<i32>(lagBins[lagBinsOffset + index]);
  let weightShift = bitcast<i32>(weightBins[weightBinsOffset + row]);
  let lag = select(output[outputOffset + index], scaledLag[scaledLagOffset + index], lagShift != 0i);
  let weightSum = select(weightSums[weightSumsOffset + row], scaledWeights[scaledWeightsOffset + row], weightShift != 0i);
  let relativeShift = weightShift - lagShift;
  if (relativeShift == 0i || !(weightSum > 0.0) ||
      !getLagFiniteNonzero(lag) || !getLagFiniteNonzero(weightSum)) {
    output[outputOffset + index] = select(0.0, lag / weightSum, weightSum > 0.0);
    return;
  }
  let numerator = frexp(lag);
  let denominator = frexp(weightSum);
  let quotient = frexp(numerator.fract / denominator.fract);
  let exponent = quotient.exp + numerator.exp - denominator.exp + relativeShift;
  if (exponent > 128i) {
    // A weighted average of finite values is bounded by those values. Rounding can
    // round a result at the float32 limit up to 2^128.
    output[outputOffset + index] = sign(quotient.fract) * 3.4028234663852886e38f;
    return;
  }
  output[outputOffset + index] = ldexp(quotient.fract, exponent);`})),b}};function A(e,t,n,r,i,a,o,c){let l=n.offsets.length-1,d=l*r,f=s(e,`${t}-lag-bins`,`uint32`,d),m=s(e,`${t}-weight-bins`,`uint32`,l);return{lag:{name:`lagBins`,view:f,type:`u32`,access:`read`},weights:{name:`weightBins`,view:m,type:`u32`,access:`read`},nodes:[u(e,{id:`${t}-clear-normalization-bins`,operation:w,invocationCount:d,bindings:[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},a,o,{name:`lagBins`,view:f,type:`u32`,access:`read_write`},{name:`weightBins`,view:m,type:`u32`,access:`read_write`}],declarations:`${D}
fn getScaleCandidate(value: f32) -> u32 {
  let magnitude = getLagMagnitude(value);
  return select(0u, LAG_SCALE_CANDIDATE, magnitude < 0x00800000u || magnitude >= 0x7f800000u);
}`,body:`let row = index / ${r}u;
  let begin = min(offsets[offsetsOffset + row], ${n.neighbors.length}u);
  let end = min(offsets[offsetsOffset + row + 1u], ${n.neighbors.length}u);
  let count = max(end, begin) - begin;
  let headroom = 32u - countLeadingZeros(max(1u, count) - 1u);
  lagBins[lagBinsOffset + index] = headroom | getScaleCandidate(lag[lagOffset + index]);
  if (index % ${r}u == 0u) {
    weightBins[weightBinsOffset + row] = headroom | getScaleCandidate(weightSums[weightSumsOffset + row]);
  }`}),p(e,{id:`${t}-normalization-bins`,operation:w,offsets:n.offsets,itemCapacity:n.neighbors.length,laneCount:r,bindings:[...i,{name:`lagBins`,view:f,type:`atomic<u32>`,access:`read_write`},{name:`weightBins`,view:m,type:`atomic<u32>`,access:`read_write`}],declarations:`${D}
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  ${c} { return; }
  let lagIndex = lagBinsOffset + row * ${r}u + lane;
  let lagState = atomicLoad(&lagBins[lagIndex]);
  let weightIndex = weightBinsOffset + row;
  var weightState = 0u;
  if (lane == 0u) { weightState = atomicLoad(&weightBins[weightIndex]); }
  let checkLag = (lagState & LAG_SCALE_CANDIDATE) != 0u;
  let checkWeights = (weightState & LAG_SCALE_CANDIDATE) != 0u;
  if (!checkLag && !checkWeights) { return; }
  let weight = weights[weightsOffset + item];
  if (!getLagFiniteNonzero(weight)) { return; }
  let weightExponent = frexp(weight).exp;
  if (checkWeights) {
    let flags = getLagExponentBin(weightExponent) |
      select(0u, LAG_TINY_TERM, getLagMagnitude(weight) < 0x00800000u);
    if ((weightState & flags) != flags) {
      atomicOr(&weightBins[weightIndex], flags);
    }
  }
  if (!checkLag) { return; }
  let value = values[valuesOffset + neighbor * ${r}u + lane];
  if (getLagFiniteNonzero(value)) {
    let exponent = weightExponent + frexp(value).exp;
    var flags = getLagExponentBin(exponent);
    if (exponent <= -124i && getLagMagnitude(weight * value) < 0x00800000u) {
      flags |= LAG_TINY_TERM;
    }
    if ((lagState & flags) != flags) {
      atomicOr(&lagBins[lagIndex], flags);
    }
  }
}`})]}}function j(e){return{overflow:e.status?.overflow,candidateOverflow:e.status?.candidateOverflow}}export{k as t};