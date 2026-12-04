import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-statistics-bindings-Du05cp3H.js";import{a as n,l as r,n as i,s as a,t as o}from"./spatial-weights-loss-CW3ZOBX8.js";import{t as s}from"./kernel-shape-name-CzYojROk.js";import{l as c}from"./spatial-context-DmS4L1rK.js";import{d as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./gpu-reduction-3lRYdrui.js";import{s as d,u as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as p,_ as m,j as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as v,t as y}from"./spatial-weights-PUAK1p6Y.js";import{d as b}from"./wgsl-common-BKrfDSni.js";import{t as x}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as S}from"./spatial-weights-aliases-KVlzJVdO.js";import{a as C,o as w,s as T}from"./weights-construction-snapshot-BSTQgOz3.js";import{s as E}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as D}from"./spatial-weights-parameters-9JVKl6hV.js";function O(e){let{weights:t,operation:n,output:r,bandwidth:i}=e;return{offsets:t.offsets,neighbors:n===`average-reciprocal`?t.neighbors:void 0,source:n===`kernel`?void 0:t.weights,output:r??t.weights,distances:n===`kernel`?t.distances:void 0,bandwidth:n===`kernel`&&typeof i==`object`?i:void 0}}var k=`
${x}
struct SpatialWeightsDoubleScale {
  value: f32,
  useScaledQuotient: u32,
}
fn getSpatialWeightsDoubleScale(total: f32, desiredTotal: f32) -> SpatialWeightsDoubleScale {
  if (!(total > 0.0) || !isFiniteFloat(total)) {
    return SpatialWeightsDoubleScale(0.0, 0u);
  }
  let denominator = frexp(total);
  let numerator = frexp(desiredTotal);
  let exponent = numerator.exp - denominator.exp;
  // Decide before forming a quotient that could overflow. At an exponent gap
  // of 128 the quotient fits exactly when numerator.fract < denominator.fract.
  let useScaledQuotient = exponent > 128i ||
    (exponent == 128i && numerator.fract >= denominator.fract);
  var scale = 0.0;
  if (!useScaledQuotient) { scale = desiredTotal / total; }
  return SpatialWeightsDoubleScale(scale, u32(useScaledQuotient));
}
fn halveSpatialWeight(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  // Exact halving of a positive normal word. Integer exponent subtraction
  // cannot be factored back into the overflowing original float sum.
  if (bits >= 0x01000000u && bits < 0x7f800000u) {
    return bitcast<f32>(bits - 0x00800000u);
  }
  return 0.5 * value;
}
fn averageSpatialWeights(forward: f32, reverse: f32) -> f32 {
  // Any overflowing finite nonnegative sum has an operand at least 2^127.
  // Inspect source words before adding; overflow is not a portable branch predicate.
  if (max(bitcast<u32>(forward), bitcast<u32>(reverse)) >= 0x7f000000u) {
    return halveSpatialWeight(forward) + halveSpatialWeight(reverse);
  }
  return 0.5 * (forward + reverse);
}
`,A=`GPUSpatialWeightsTransform`,j=2**-149,M=[`gaussian`,`triangular`,`epanechnikov`,`quartic`,`uniform`],N=1.0000001,P={row:`row`,binary:`binary`,kernel:`kernel`,"average-reciprocal":`symmetric`,double:`double`,variance:`variance`},F=Object.keys(P);function I(t,n){e(t,F.includes(n),`operation received ${String(n)}; expected one of ${F.join(`, `)}. 'average-reciprocal' averages w_ij and w_ji.`)}function L(e){let t=e.weights.information,n=t?.symmetric===!0,r=e.operation===`binary`||e.operation===`double`||e.operation===`average-reciprocal`;return{rowCount:e.weights.offsets.length-1,transform:P[e.operation],symmetric:n&&r?!0:`unknown`,hasSelfWeights:t?.hasSelfWeights,provenance:{...t?.provenance,source:A,...e.operation===`kernel`&&typeof e.bandwidth==`number`?{radius:e.bandwidth}:{}}}}var R=class{id;props;transformOutput;inputIncomplete;outputWeights;bandwidthValues;constructor(t){let n=C(t,[`id`,`operation`,`weights`,`output`,`doubleSum`,`kernel`,`bandwidth`,`spatialContext`]),o=n.output,l=o&&!(`buffer`in o)?C(o,[`weights`,`status`]):void 0,u=Object.freeze({...n,output:o&&`buffer`in o?o:l?.weights,weights:w(n.weights),...n.spatialContext?{spatialContext:T(n.spatialContext)}:{}}),d=u.id??`spatial-weights-transform`;if(this.id=d,this.transformOutput=u.output,u.kernel!==void 0&&s(d,u.kernel,M),I(d,u.operation),v(d,u.weights),S(d,{output:u.output??u.weights.weights},{offsets:u.weights.offsets,neighbors:u.weights.neighbors,distances:u.weights.distances,...Object.fromEntries(Object.entries(u.weights.status??{}).map(([e,t])=>[`status.${e}`,t]))}),g(d,[u.output??u.weights.weights],[u.weights.offsets,u.operation===`average-reciprocal`?u.weights.neighbors:void 0,u.operation===`kernel`?u.weights.distances:void 0]),u.weights.spatialContext&&u.spatialContext&&c(d,u.weights.spatialContext,u.spatialContext,{purpose:u.operation===`kernel`?`metric-results`:`coordinates`}),u.output){if(h(u.output,[`float32`],`${d} output`),u.output.length!==u.weights.neighbors.length)throw Error(`${d} output length must equal the slot capacity`);u.operation!==`kernel`&&(e(d,u.output.buffer!==u.weights.weights.buffer||u.output.byteOffset===u.weights.weights.byteOffset,`output in the source buffer must use the same byte range; use the exact source view or a separate buffer`),u.output.buffer!==u.weights.weights.buffer&&g(d,{output:u.output},{"weights.weights":u.weights.weights}))}if(u.operation===`kernel`){if(!u.weights.distances)throw Error(`${d} 'kernel' needs weights.distances`);let{bandwidth:e}=u;if(e===void 0)throw Error(`${d} 'kernel' needs a bandwidth`);if(typeof e==`number`?(_(d,`bandwidth`,e,j),this.bandwidthValues=D({bandwidth:e})):e!==`adaptive`&&(h(e,[`float32`],`${d} bandwidth`),m(d,`bandwidth.length`,e.length,1),g(d,[u.output??u.weights.weights],[e])),e===`adaptive`&&u.weights.information?.provenance?.criterion!==`knn`)throw Error(`${d} bandwidth 'adaptive' needs kNN weights`)}if(u.doubleSum!==void 0&&![`one`,`rows`].includes(u.doubleSum))throw Error(`${d} doubleSum must be 'one' or 'rows'`);if(u.operation===`average-reciprocal`&&(!u.output||u.output.buffer===u.weights.weights.buffer&&u.output.byteOffset===u.weights.weights.byteOffset))throw Error(`${d} 'average-reciprocal' needs a separate output`);let f=r([u.weights],d,!0);this.inputIncomplete=a(d,l?.status,[u.weights.offsets,u.weights.neighbors,u.weights.weights,u.weights.distances,u.weights.neighborCounts,...Object.values(u.weights.status??{}),u.output,typeof u.bandwidth==`object`?u.bandwidth:void 0]),this.props=l?Object.freeze({...u,output:Object.freeze({weights:u.output,...l.status?{status:Object.freeze({inputIncomplete:this.inputIncomplete})}:{}})}):u;let p=i(d,u.weights.offsets,f,u.weights.status?.complete),b=y({...u.weights,weights:u.output??u.weights.weights},{information:L(u),status:u.weights.status});this.outputWeights=p?{...b,status:{...b.status,complete:p}}:b}isInPlace(){let{weights:e}=this.props,t=this.transformOutput;return!t||t.buffer===e.weights.buffer&&t.byteOffset===e.weights.byteOffset&&t.length===e.weights.length}getCommandNodes(e){let{id:t,props:i,inputIncomplete:a}=this,s=r([i.weights],t,!0);p(t,e,[a]);let c=[...o(e,t,s,this.outputWeights.status?.complete),...n(e,t,s.complete,a)];return[...this.getTransformNodes(e),...c]}getTransformNodes(e){t(e,this.id,O({...this.props,output:this.transformOutput}),{"row scratch":this.props.operation===`double`||this.props.operation===`variance`?(this.props.weights.offsets.length-1)*4:0});let{id:n,props:r}=this,{weights:i,operation:a}=r;p(n,e,[i.offsets,i.neighbors,i.weights,i.distances,...Object.values(i.status??{}),this.transformOutput,typeof r.bandwidth==`object`?r.bandwidth:void 0]);let o=i.offsets.length-1,c=i.neighbors.length,m=this.isInPlace(),h=m?`values`:`source`,g=[{name:`offsets`,view:i.offsets,type:`u32`,access:`read`},...m?[{name:`values`,view:i.weights,type:`f32`,access:`read_write`}]:[{name:`source`,view:i.weights,type:`f32`,access:`read`},{name:`values`,view:this.transformOutput,type:`f32`,access:`read_write`}]],_=e=>`${h}[${h}Offset + ${e}]`,v=(e,t)=>`values[valuesOffset + ${e}] = ${t};`,y=`let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];`,x=b;if(a===`row`)return[d(e,{id:`${n}-row`,operation:A,variant:`row`,bindings:g,invocationCount:o,declarations:x,body:`${y}
  var sum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    sum += ${_(`slot`)};
  }
  let scale = select(0.0, 1.0 / sum, sum > 0.0 && isFiniteFloat(sum));
  for (var slot = begin; slot < end; slot++) {
    ${v(`slot`,`${_(`slot`)} * scale`)}
  }`})];if(a===`double`||a===`variance`){let t=l(e,`${n}-partials`,`float32`,o),i=l(e,`${n}-total`,`float32`,1),s=a===`variance`,c=`var squares = 0.0;
  var sum = 0.0;
  var maximum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    let value = ${_(`slot`)};
    sum += value;
    squares += value * value;
    maximum = max(maximum, value);
  }
  var norm = sqrt(squares);
  var valid = norm > 0.0 && isFiniteFloat(norm) && isFiniteFloat(sum);
  var normalizationScale = 1.0;
  // Preserve the established arithmetic for ordinary rows. Rescale only when
  // the squared norm overflows or enters the float32 underflow range.
  if ((!valid || squares < 1.1754943508222875e-38) && maximum > 0.0 && isFiniteFloat(maximum)) {
    normalizationScale = maximum;
    squares = 0.0;
    sum = 0.0;
    for (var slot = begin; slot < end; slot++) {
      let value = ${_(`slot`)} / maximum;
      sum += value;
      squares += value * value;
    }
    norm = sqrt(squares);
    valid = norm > 0.0 && isFiniteFloat(norm) && isFiniteFloat(sum);
  }`,f=s?`let totalValue = total[totalOffset];
  let scale = select(0.0, f32(ROWS) / totalValue, totalValue > 0.0 && isFiniteFloat(totalValue));`:`let totalValue = total[totalOffset];
  let normalization = getSpatialWeightsDoubleScale(totalValue, ${r.doubleSum===`rows`?`f32(ROWS)`:`1.0`});
  let scale = normalization.value;`;return[d(e,{id:`${n}-partials`,operation:A,variant:`${a}-partials`,bindings:[...g,{name:`partials`,view:t,type:`f32`,access:`read_write`}],invocationCount:o,declarations:x,body:`${y}
  ${s?`${c}
  partials[partialsOffset + index] = select(0.0, sum / norm, valid);`:`var sum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    sum += ${_(`slot`)};
  }
  // Retain a nonfinite partial so the global total suppresses every row.
  partials[partialsOffset + index] = sum;`}`}),...new u({id:`${n}-reduce`,input:t,output:i,operation:`sum`}).getCommandNodes(e),d(e,{id:`${n}-apply`,operation:A,variant:`${a}-apply`,bindings:[...g,{name:`total`,view:i,type:`f32`,access:`read`}],invocationCount:o,declarations:`${x}\n${s?``:k}\nconst ROWS: u32 = ${o}u;`,body:`${y}
  ${f}
  ${s?`${c}
  let rowScale = select(0.0, scale / norm, valid);`:`let rowScale = scale;`}
  for (var slot = begin; slot < end; slot++) {
    var value = ${_(`slot`)};
    ${s?`if (normalizationScale != 1.0) { value = value / normalizationScale; }`:``}
    var result = value * rowScale;
    ${s?``:`if (normalization.useScaledQuotient != 0u) {
      result = getScaledQuotient(value, totalValue, 1.0, 0i) * ${r.doubleSum===`rows`?`f32(ROWS)`:`1.0`};
    }`}
    ${v(`slot`,`select(0.0, result, isFiniteFloat(result) && result >= 0.0)`)}
  }`})]}if(a===`binary`)return[d(e,{id:`${n}-binary`,operation:A,variant:`binary`,bindings:g,invocationCount:o,body:`${y}
  for (var slot = begin; slot < end; slot++) {
    ${v(`slot`,`select(0.0, 1.0, ${_(`slot`)} > 0.0)`)}
  }`})];if(a===`kernel`){let t=s(n,r.kernel??`triangular`,M),a=r.bandwidth,c=a===`adaptive`?void 0:E(e,`${n}-parameters`,typeof a==`number`?this.bandwidthValues:a),l=[g[0],{name:`distances`,view:i.distances,type:`f32`,access:`read`},{name:`values`,view:this.transformOutput??i.weights,type:`f32`,access:`read_write`},...c?[{name:`parameters`,view:c.parameters,type:`f32`,access:`read`}]:[]],u={gaussian:`exp(-0.5 * z * z) * 0.3989422804014327`,triangular:`max(1.0 - z, 0.0)`,epanechnikov:`0.75 * max(1.0 - z * z, 0.0)`,quartic:`0.9375 * max(1.0 - z * z, 0.0) * max(1.0 - z * z, 0.0)`,uniform:`select(0.0, 0.5, z <= 1.0)`}[t];return[...c?.nodes??[],d(e,{id:`${n}-kernel`,operation:A,variant:`kernel`,bindings:l,invocationCount:o,declarations:x,body:`${y}
  ${a===`adaptive`?`var bandwidth = 0.0;
  for (var slot = begin; slot < end; slot++) {
    bandwidth = max(bandwidth, distances[distancesOffset + slot]);
  }
  // libpysal Kernel: h_i = (distance of the k-th neighbor) * eps, eps = 1.0000001.
  bandwidth = bandwidth * ${f(N)};`:`let bandwidth = parameters[parametersOffset];`}
  for (var slot = begin; slot < end; slot++) {
    let z = select(0.0, distances[distancesOffset + slot] / bandwidth, bandwidth > 0.0);
    let weight = ${u};
    ${v(`slot`,`select(0.0, weight, isFiniteFloat(z) && z >= 0.0 && isFiniteFloat(weight) && weight >= 0.0)`)}
  }`})]}return[d(e,{id:`${n}-average-reciprocal`,operation:A,variant:`average-reciprocal`,bindings:[g[0],{name:`neighbors`,view:i.neighbors,type:`u32`,access:`read`},g[1],g[2]],invocationCount:c,declarations:`${x}\n${k}\nconst ROWS: u32 = ${o}u;`,body:`if (index >= offsets[offsetsOffset + ROWS]) {
    return;
  }
  var row = 0u;
  var high = ROWS;
  while (row + 1u < high) {
    let middle = (row + high) / 2u;
    if (offsets[offsetsOffset + middle] <= index) {
      row = middle;
    } else {
      high = middle;
    }
  }
  let neighbor = neighbors[neighborsOffset + index];
  var reverse = 0.0;
  if (neighbor < ROWS) {
    var low = offsets[offsetsOffset + neighbor];
    var upper = offsets[offsetsOffset + neighbor + 1u];
    while (low < upper) {
      let middle = (low + upper) / 2u;
      let candidate = neighbors[neighborsOffset + middle];
      if (candidate == row) {
        reverse = source[sourceOffset + middle];
        break;
      }
      if (candidate < row) {
        low = middle + 1u;
      } else {
        upper = middle;
      }
    }
  }
  values[valuesOffset + index] = averageSpatialWeights(source[sourceOffset + index], reverse);`})]}};export{O as a,k as i,N as n,I as r,R as t};