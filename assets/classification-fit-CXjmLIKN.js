import{t as e}from"./gpu-class-assignment-DXcRTBZJ.js";import{d as t,v as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-sort-DJW-ayr2.js";import{t as i}from"./rounded-difference-wgsl-DgXXQtNj.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,D as s,_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as f}from"./spatial-output-validation-j0DABPkV.js";import{n as p}from"./define-run-CmSjKmXo.js";import{Tm as m}from"./entry-preview-BpX85BBF.js";import{l as h,n as g,t as _}from"./dynamics-oXTQErkn.js";import{c as v,i as y,r as b}from"./geometry-BfcyBcN8.js";import{t as x}from"./gather-45TOX1fq.js";import{l as S,r as C,u as w}from"./regions-CgWE-U7C.js";var T=`GPUClassificationFit`,E=256,D=256,O=256,k=16,A=class{id;props;constructor(e){e={...e,output:{...e.output}};let t=e.id??`classification-fit`;this.id=t,this.props=e;let{values:r,classes:i,classCount:a,mask:o,output:s}=e;if(l(r,[`float32`],`${t} values`),n(i,`${t} classes`),c(t,`classCount`,a,1,D),r.length<1)throw Error(`${t} values must hold at least one row`);if(i.length!==r.length)throw Error(`${t} classes length must equal values length`);if(o&&(n(o,`${t} mask`),o.length!==r.length))throw Error(`${t} mask length must equal values length`);let d=a+1;n(s.counts,`${t} counts`),l(s.medians,[`float32`],`${t} medians`),l(s.absoluteDeviations,[`float32`],`${t} absoluteDeviations`),l(s.squaredDeviations,[`float32`],`${t} squaredDeviations`);for(let[e,n]of[[`counts`,s.counts],[`medians`,s.medians],[`absoluteDeviations`,s.absoluteDeviations],[`squaredDeviations`,s.squaredDeviations]])if(n.length!==d)throw Error(`${t} ${e} length must equal classCount + 1`);if(s.summary&&(l(s.summary,[`float32`],`${t} summary`),s.summary.length!==5))throw Error(`${t} summary length must equal the summary layout`);u(t,[s.counts,s.medians,s.absoluteDeviations,s.squaredDeviations,s.summary],[r,i,o]),f(t,s,[[s.counts,s.medians,s.absoluteDeviations,s.squaredDeviations],...s.summary?[{read:[s.absoluteDeviations,s.squaredDeviations],write:[s.summary]}]:[]])}getCommandNodes(e){let{id:n,props:c}=this,{values:l,classes:u,classCount:f,mask:p,output:m}=c;s(n,e,[l,u,p,m.counts,m.medians,m.absoluteDeviations,m.squaredDeviations,m.summary]);let h=l.length,g=f+1;d(e,n,{values:l,classes:u,mask:p,...m}),o(e.device,n,`scaled deviations scratch`,g*3*4,`reduce classCount`);for(let[t,r]of[[`sorted row scratch`,h*4],[`sort histogram`,h>O?Math.ceil(h/O)*k*4:0]])o(e.device,n,t,r,`reduce values rows`);let _=t(e,`${n}-value-keys`,`uint32`,h),v=t(e,`${n}-row-ids`,`uint32`,h),y=t(e,`${n}-sorted-value-keys`,`uint32`,h),b=t(e,`${n}-rows-by-value`,`uint32`,h),x=t(e,`${n}-class-keys`,`uint32`,h),S=t(e,`${n}-sorted-class-keys`,`uint32`,h),C=t(e,`${n}-rows-by-class`,`uint32`,h),w=t(e,`${n}-scaled-deviations`,`float32`,g*3),D=Math.floor((126-Math.ceil(Math.log2(h)))/2),A=`const ROWS: u32 = ${h}u;
const CLASSES: u32 = ${f}u;
const UNCOUNTED_KEY: u32 = 0xffffffffu;`;return[a(e,{id:`${n}-keys`,operation:T,variant:`keys`,bindings:[{name:`values`,view:l,type:`f32`,access:`read`},{name:`classes`,view:u,type:`u32`,access:`read`},...p?[{name:`mask`,view:p,type:`u32`,access:`read`}]:[],{name:`valueKeys`,view:_,type:`u32`,access:`read_write`},{name:`rowIds`,view:v,type:`u32`,access:`read_write`}],invocationCount:h,declarations:A,body:`let value = values[valuesOffset + index];
  let bits = bitcast<u32>(value);
  // WGSL gives no NaN guarantees to comparisons: counted values have a non-all-ones exponent.
  let counted = (bits & 0x7f800000u) != 0x7f800000u && classes[classesOffset + index] < CLASSES
    && ${p?`mask[maskOffset + index] != 0u`:`true`};
  // Order-preserving key; the all-ones key (above every finite value) marks uncounted rows.
  let key = select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
  valueKeys[valueKeysOffset + index] = select(UNCOUNTED_KEY, key, counted);
  rowIds[rowIdsOffset + index] = index;`}),...new r({id:`${n}-value-sort`,keys:_,values:v,outputKeys:y,outputValues:b}).getCommandNodes(e),a(e,{id:`${n}-class-keys`,operation:T,variant:`class-keys`,bindings:[{name:`sortedValueKeys`,view:y,type:`u32`,access:`read`},{name:`rowsByValue`,view:b,type:`u32`,access:`read`},{name:`classes`,view:u,type:`u32`,access:`read`},{name:`classKeys`,view:x,type:`u32`,access:`read_write`}],invocationCount:h,declarations:A,body:`let counted = sortedValueKeys[sortedValueKeysOffset + index] != UNCOUNTED_KEY;
  classKeys[classKeysOffset + index] =
    select(CLASSES, classes[classesOffset + rowsByValue[rowsByValueOffset + index]], counted);`}),...new r({id:`${n}-class-sort`,keys:x,values:b,outputKeys:S,outputValues:C,keyBits:Math.max(1,Math.ceil(Math.log2(f+1)))}).getCommandNodes(e),a(e,{id:`${n}-stats`,operation:T,variant:`stats`,bindings:[{name:`values`,view:l,type:`f32`,access:`read`},{name:`sortedClassKeys`,view:S,type:`u32`,access:`read`},{name:`rowsByValue`,view:b,type:`u32`,access:`read`},{name:`rowsByClass`,view:C,type:`u32`,access:`read`},{name:`counts`,view:m.counts,type:`u32`,access:`read_write`},{name:`medians`,view:m.medians,type:`f32`,access:`read_write`},{name:`deviations`,view:w,type:`f32`,access:`read_write`}],invocationCount:(f+1)*E,workgroupSize:E,guardIndex:!1,declarations:`${A}
const LANES: u32 = ${E}u;
${i}
var<workgroup> scratch: array<f32, ${E}>;

fn reduceSum(value: f32, lane: u32) -> f32 {
  workgroupBarrier();
  scratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      scratch[lane] += scratch[lane + stride];
    }
    workgroupBarrier();
  }
  return scratch[0];
}

// First position in sortedClassKeys whose key is at least bound. In-kernel on purpose:
// GPUGallopingSearch is a batch node and would add a pass and a buffer.
fn lowerBound(bound: u32) -> u32 {
  var low = 0u;
  var high = ROWS;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (sortedClassKeys[sortedClassKeysOffset + middle] < bound) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}

fn valueAt(slot: u32, position: u32) -> f32 {
  // Slot CLASSES (all counted rows) reads the value-ordered rows, a class slot its class segment.
  let row = select(
    rowsByClass[rowsByClassOffset + position],
    rowsByValue[rowsByValueOffset + position],
    slot == CLASSES
  );
  return values[valuesOffset + row];
}

fn getDeviationExponent(minimum: f32, maximum: f32) -> i32 {
  let magnitude = max(abs(minimum), abs(maximum));
  let magnitudeExponent = (bitcast<u32>(magnitude) >> 23u) & 255u;
  if (magnitudeExponent >= 127u + ${D}u) {
    return frexp(magnitude).exp - 1;
  }
  // Scale tiny observations before subtraction. Adjacent normal observations can have a
  // subnormal difference even when their own bits are normal.
  let tinyExponent = 127u - 60u;
  if (magnitude > 0.0 && magnitudeExponent < tinyExponent) {
    return max(-126, frexp(magnitude).exp - 1);
  }
  let span = maximum - minimum;
  // The observations can also share an offset large relative to their nonzero span.
  let spanExponent = (bitcast<u32>(span) >> 23u) & 255u;
  if (span > 0.0 && spanExponent < tinyExponent) {
    return frexp(span).exp - 1;
  }
  return 0;
}

fn scaleObservation(value: f32, exponent: i32) -> f32 {
  if (exponent == 0) { return value; }
  return ldexp(value, exponent);
}

fn getMedianMidpoint(lower: f32, upper: f32, extreme: bool) -> f32 {
  // Opposite signs allow addition before halving, even for the largest finite endpoints.
  if (((bitcast<u32>(lower) ^ bitcast<u32>(upper)) & 0x80000000u) != 0u) {
    if (extreme) { return ldexp(lower + upper, -1); }
    return lower * 0.5 + upper * 0.5;
  }
  return lower + (upper - lower) * 0.5;
}`,body:`let slot = index / LANES;
  let lane = localInvocationIndex;
  let start = select(lowerBound(slot), 0u, slot == CLASSES);
  let end = lowerBound(select(slot + 1u, CLASSES, slot == CLASSES));
  let count = end - start;
  var median = 0.0;
  var publishedMedian = 0.0;
  var exponent = 0i;
  if (count > 0u) {
    exponent = getDeviationExponent(valueAt(slot, start), valueAt(slot, end - 1u));
    let lower = valueAt(slot, start + (count - 1u) / 2u);
    let upper = valueAt(slot, start + count / 2u);
    if (exponent == 0) {
      median = getMedianMidpoint(lower, upper, false);
      publishedMedian = median;
    } else {
      median = getMedianMidpoint(scaleObservation(lower, -exponent),
        scaleObservation(upper, -exponent), true);
      if (count % 2u == 1u) {
        publishedMedian = lower;
      } else {
        // A wide class may contain two tiny central observations. Choose any upward
        // scale for the midpoint from those two values alone.
        let midpointExponent = min(0, getDeviationExponent(lower, upper));
        publishedMedian = scaleObservation(getMedianMidpoint(
          scaleObservation(lower, -midpointExponent),
          scaleObservation(upper, -midpointExponent), true), midpointExponent);
      }
    }
  }
  var partialSum = 0.0;
  // Class keys are generated in 0..CLASSES and CLASSES <= 256. Their high bits are a
  // GPU-resident zero that fixes subtraction rounding without another storage binding.
  let runtimeZero = sortedClassKeys[sortedClassKeysOffset] >> 9u;
  let origin = median;
  for (var position = start + lane; position < end; position += LANES) {
    let value = scaleObservation(valueAt(slot, position), -exponent);
    partialSum += getRoundedDifference(value, origin, runtimeZero);
  }
  let mean = reduceSum(partialSum, lane) / f32(max(count, 1u));
  var partialAbsolute = 0.0;
  var partialSquared = 0.0;
  for (var position = start + lane; position < end; position += LANES) {
    let value = scaleObservation(valueAt(slot, position), -exponent);
    partialAbsolute += abs(value - median);
    let centered = getRoundedDifference(getRoundedDifference(value, origin, runtimeZero), mean, runtimeZero);
    partialSquared += centered * centered;
  }
  let absolute = reduceSum(partialAbsolute, lane);
  let squared = reduceSum(partialSquared, lane);
  if (lane == 0u) {
    counts[countsOffset + slot] = count;
    medians[mediansOffset + slot] = publishedMedian;
    let base = deviationsOffset + 3u * slot;
    deviations[base] = absolute;
    deviations[base + 1u] = squared;
    deviations[base + 2u] = f32(exponent);
  }`}),a(e,{id:`${n}-${m.summary?`summary`:`deviations`}`,operation:T,variant:m.summary?`summary`:`deviations`,bindings:[{name:`deviations`,view:w,type:`f32`,access:`read`},{name:`absoluteDeviations`,view:m.absoluteDeviations,type:`f32`,access:`read_write`},{name:`squaredDeviations`,view:m.squaredDeviations,type:`f32`,access:`read_write`},...m.summary?[{name:`summary`,view:m.summary,type:`f32`,access:`read_write`}]:[]],invocationCount:g,declarations:`const CLASSES: u32 = ${f}u;

struct ScaledDeviation {
  value: f32,
  exponent: i32,
}

fn restoreUnits(deviation: ScaledDeviation) -> f32 {
  if (deviation.exponent == 0) { return deviation.value; }
  // A squared deviation can carry twice the exponent of a finite observation.
  let halfExponent = deviation.exponent / 2;
  return ldexp(ldexp(deviation.value, halfExponent), deviation.exponent - halfExponent);
}

fn loadDeviation(slot: u32, degree: u32) -> ScaledDeviation {
  let base = deviationsOffset + 3u * slot;
  return ScaledDeviation(deviations[base + degree - 1u], i32(deviations[base + 2u]) * i32(degree));
}

${m.summary?`
fn addDeviation(total: ScaledDeviation, term: ScaledDeviation) -> ScaledDeviation {
  if (term.value == 0.0) { return total; }
  if (total.value == 0.0) { return term; }
  if (total.exponent == term.exponent) {
    return ScaledDeviation(total.value + term.value, total.exponent);
  }
  let commonExponent = max(total.exponent, term.exponent);
  return ScaledDeviation(
    ldexp(total.value, total.exponent - commonExponent) +
    ldexp(term.value, term.exponent - commonExponent),
    commonExponent
  );
}

fn getFit(within: ScaledDeviation, overall: ScaledDeviation) -> f32 {
  if (within.value == 0.0 || overall.value == 0.0) { return 1.0; }
  var numerator = within.value;
  var denominator = overall.value;
  if (within.exponent != overall.exponent) {
    let commonExponent = max(within.exponent, overall.exponent);
    numerator = ldexp(numerator, within.exponent - commonExponent);
    denominator = ldexp(denominator, overall.exponent - commonExponent);
  }
  // A rounded reciprocal and fused subtraction can leave a residual even for equal sums.
  // Compare the scaled words before division and keep the ordinary expression below.
  if ((within.exponent != 0 || overall.exponent != 0) &&
      bitcast<u32>(numerator) == bitcast<u32>(denominator)) {
    return 0.0;
  }
  return 1.0 - numerator / denominator;
}`:``}`,body:`let absolute = loadDeviation(index, 1u);
  let squared = loadDeviation(index, 2u);
  absoluteDeviations[absoluteDeviationsOffset + index] = restoreUnits(absolute);
  squaredDeviations[squaredDeviationsOffset + index] = restoreUnits(squared);
  ${m.summary?`if (index == CLASSES) {
    var withinAbsolute = ScaledDeviation(0.0, 0);
    var withinSquared = ScaledDeviation(0.0, 0);
    for (var slot = 0u; slot < CLASSES; slot++) {
      withinAbsolute = addDeviation(withinAbsolute, loadDeviation(slot, 1u));
      withinSquared = addDeviation(withinSquared, loadDeviation(slot, 2u));
    }
    summary[summaryOffset + 0u] = getFit(withinAbsolute, absolute);
    summary[summaryOffset + 1u] = restoreUnits(withinAbsolute);
    summary[summaryOffset + 2u] = restoreUnits(absolute);
    summary[summaryOffset + 3u] = getFit(withinSquared, squared);
    summary[summaryOffset + 4u] = restoreUnits(withinSquared);
  }`:``}`})]}},j=p({parameters:m,caption:`Class medians (top) and summed absolute deviations from them (bottom), over all periods.`,createInputs:({random:e,world:t})=>{let n=g(e,t);return{...n,focus:{tract:b(n.tracts,t)}}},build(t,{tracts:n,values:r},i){let a=i.classCount,o=t.allocate(`classes`,`uint32`,r.length),s=t.upload(`values`,`float32`,r);t.graph.add(new e({values:s.view,breaks:t.upload(`breaks`,`float32`,_(r,a,i.quantile===1)).view,classCount:t.upload(`class-count`,`uint32`,Uint32Array.of(a)).view,output:o.view}));let c=t.allocate(`counts`,`uint32`,a+1),l=t.allocate(`summary`,`float32`,5),u=t.allocate(`medians`,`float32`,a+1),d=t.allocate(`absolute-deviations`,`float32`,a+1);t.graph.add(new A({values:s.view,classes:o.view,classCount:a,output:{counts:c.view,medians:u.view,absoluteDeviations:d.view,squaredDeviations:t.allocate(`squared-deviations`,`float32`,a+1).view,summary:l.view}}));let f=v(t,n);return{outputs:{classes:o,counts:c,summary:l,medians:u,deviations:d,medianBars:x(t,u,a,`median-bars`),deviationBars:x(t,d,a,`deviation-bars`),highlight:C(t,{tracts:n}),...f},update:e=>f.owners.write(h(n.triangleOwners,n.count,e.period))}},rebuildOn:[`classCount`,`quantile`],interaction:{kind:`probe`,hint:`hover a tract`,rest:({inputs:e,toUnit:t})=>t([e.tracts.centers[e.focus.tract*2],e.tracts.centers[e.focus.tract*2+1]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=y(t.tracts,e.x,e.y);a>=0&&(t.focus.tract=a);let o=i(n.classes);if(!o)return{};let s=o.subarray(r.period*t.tracts.count,(r.period+1)*t.tracts.count),c=s[t.focus.tract],l=w(t,s,c,n.highlight),u=i(n.medians)?.[c],d=i(n.counts)?.[c],f=i(n.deviations)?.[c],p=f!==void 0&&d?f/d:void 0;return{focus:c,readout:`class ${c+1} · ${l} tracts · median ${u?.toFixed(2)??`...`} · mean deviation ${p?.toFixed(3)??`...`}`}}},draw:({inputs:e,outputs:t,values:n})=>[{layer:`polygons`,positions:t.vertices,indices:t.indices,owners:t.owners,values:t.classes,triangleCount:e.tracts.triangleCount,ramp:`sequential`,range:[0,n.classCount-1]},{layer:`lines`,context:!0,segments:t.outline,count:e.tracts.outlineCount,alpha:.4},S(e,t.highlight),{layer:`chart`,kind:`bars`,values:t.medianBars,range:[0,1],rectangle:[.58,.55,.97,.92],ramp:`sequential`},{layer:`chart`,kind:`bars`,values:t.deviationBars,range:`auto`,rectangle:[.58,.08,.97,.45],ramp:`sequential`}]});export{j as default};