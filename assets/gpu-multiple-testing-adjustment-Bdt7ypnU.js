import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n,n as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-sort-DJW-ayr2.js";import{t as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as s}from"./statistics-kernel-node-DbH0yRV-.js";import{C as c,D as l,_ as u,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{r as g}from"./wgsl-common-BKrfDSni.js";var _=[`finiteTestCount`,`effectiveFamilySize`],v=`
// Tested: positive float32 bit patterns from +0 through 1, or negative zero exactly.
fn isTestedBits(bits: u32) -> bool {
  return bits <= 0x3f800000u || bits == 0x80000000u;
}`,y=`GPUMultipleTestingAdjustment`,b=256,x=1065353217,S=30,C=2**31+1,w=[`none`,`bonferroni`,`holm`,`benjamini-hochberg`,`benjamini-yekutieli`];function T(t,n,r=!1){e(t,!r||n!=null,`method is required; write none, bonferroni, holm, benjamini-hochberg or benjamini-yekutieli explicitly; received ${String(n)}`);let i=n??`none`;return e(t,w.includes(i),`method must be one of ${w.join(`, `)}, got ${String(n)}`),i}function E(e,t){let n=t??0;return u(e,`minimumFamilySize`,n,0,C-1),n}var D=[`id`,`pValues`,`method`,`minimumFamilySize`,`output`],O=class{id;props;constructor(t){let n=r(t,D),a=n.id??`multiple-testing-adjustment`,o=Object.freeze({...n,output:r(n.output,[`adjustedPValues`,..._])});this.id=a,this.props=o,T(a,o.method,!0),E(a,o.minimumFamilySize),d(o.pValues,[`float32`],`${a} pValues`),d(o.output.adjustedPValues,[`float32`],`${a} output.adjustedPValues`);let s=o.pValues.length;if(u(a,`pValues length`,s,1,C-1),o.output.adjustedPValues.length!==s)throw Error(`${a} adjustedPValues length must equal the pValues length`);for(let t of _){let n=o.output[t];n&&(i(n,`${a} output.${t}`),e(a,n.length===1,`output.${t} must hold exactly one uint32 word. Received ${n.length}`))}f(a,Object.values(o.output),[o.pValues]),m(a,o.output)}getCommandNodes(e){let{id:r,props:i}=this;l(r,e,[i.pValues,...Object.values(i.output)]),p(e,r,Object.fromEntries([i.pValues,...Object.values(i.output)].map((e,t)=>[`binding ${t}`,e])));for(let t of[i.pValues,...Object.values(i.output)])t&&c(e.device,r,`multiple testing binding`,n(t).size,`reduce rows or request larger device bindings`);c(e.device,r,`multiple testing row scratch`,i.pValues.length*4,`reduce rows or request larger device bindings`);let u=T(r,i.method),d=E(r,i.minimumFamilySize),f=i.pValues.length,m=[],C=`${g}
${h}
${v}`;if(u===`none`&&!_.some(e=>i.output[e]))return m.push(s(e,{id:`${r}-apply`,operation:y,variant:`none`,bindings:[{name:`pValues`,view:i.pValues,type:`f32`,access:`read`},{name:`adjusted`,view:i.output.adjustedPValues,type:`f32`,access:`read_write`}],invocationCount:f,declarations:C,body:`let p = pValues[pValuesOffset + index];
  adjusted[adjustedOffset + index] = select(getNaN(), p + 0.0, isTestedBits(bitcast<u32>(p)));`})),m;let w=u===`holm`||u===`benjamini-hochberg`||u===`benjamini-yekutieli`,D=t(e,`${r}-counters`,`uint32`,1),O=t(e,`${r}-family`,`uint32`,2),k=t(e,`${r}-family-scale`,`float32`,1),A=w?t(e,`${r}-keys`,`uint32`,f):void 0,j=w?t(e,`${r}-row-ids`,`uint32`,f):void 0,M=[{name:`pValues`,view:i.pValues,type:`f32`,access:`read`},{name:`counters`,view:D,type:`atomic<u32>`,access:`read_write`}];A&&j&&M.push({name:`keys`,view:A,type:`u32`,access:`read_write`},{name:`rowIds`,view:j,type:`u32`,access:`read_write`}),m.push(o(e,{id:`${r}-counters-clear`,operation:y,view:D,type:`u32`,value:`0u`}),s(e,{id:`${r}-count`,operation:y,variant:A?`count-keys`:`count`,bindings:M,invocationCount:f,declarations:`${C}
const UNTESTED_KEY: u32 = ${x}u;`,body:`let bits = bitcast<u32>(pValues[pValuesOffset + index]);
  let tested = isTestedBits(bits);
  if (tested) {
    atomicAdd(&counters[countersOffset], 1u);
  }
  ${A?`keys[keysOffset + index] = select(UNTESTED_KEY, bits & 0x7fffffffu, tested);
  rowIds[rowIdsOffset + index] = index;`:``}`}));let N=[{name:`counters`,view:D,type:`u32`,access:`read`},{name:`family`,view:O,type:`u32`,access:`read_write`},{name:`familyScale`,view:k,type:`f32`,access:`read_write`}];m.push(s(e,{id:`${r}-family`,operation:y,variant:`family`,bindings:N,invocationCount:1,declarations:`const MINIMUM_FAMILY_SIZE: u32 = ${d}u;
const EXACT_SUM_MAXIMUM_TERMS: u32 = 64u;
const EULER_MASCHERONI: f32 = 0.5772157;
// Harmonic number c(m) = sum_{i=1..m} 1/i. Exact fixed-order sum (smallest terms first) for small
// m; asymptotic series ln m + gamma + 1/(2m) - 1/(12 m^2) (error < 1/(120 m^4)) beyond.
fn getHarmonicNumber(m: u32) -> f32 {
  if (m <= EXACT_SUM_MAXIMUM_TERMS) {
    var sum = 0.0;
    for (var i = m; i >= 1u; i--) {
      sum += 1.0 / f32(i);
    }
    return sum;
  }
  let x = f32(m);
  return log(x) + EULER_MASCHERONI + 0.5 / x - 1.0 / (12.0 * x * x);
}`,body:`let tested = counters[countersOffset];
  let m = max(tested, MINIMUM_FAMILY_SIZE);
  family[familyOffset] = tested;
  family[familyOffset + 1u] = m;
  familyScale[familyScaleOffset] = ${u===`benjamini-yekutieli`?`getHarmonicNumber(m)`:`1.0`};
`}));let P=_.filter(e=>i.output[e]);if(P.length&&m.push(s(e,{id:`${r}-publish-counts`,operation:y,variant:`publish-counts`,bindings:[{name:`family`,view:O,type:`u32`,access:`read`},...P.map(e=>({name:e,view:i.output[e],type:`u32`,access:`read_write`}))],invocationCount:1,body:P.map(e=>`${e}[${e}Offset] = family[familyOffset${e===`finiteTestCount`?``:` + 1u`}];`).join(`
`)})),u===`none`||u===`bonferroni`)return m.push(s(e,{id:`${r}-apply`,operation:y,variant:u,bindings:[{name:`pValues`,view:i.pValues,type:`f32`,access:`read`},{name:`family`,view:O,type:`u32`,access:`read`},{name:`adjusted`,view:i.output.adjustedPValues,type:`f32`,access:`read_write`}],invocationCount:f,declarations:C,body:`let p = pValues[pValuesOffset + index];
  let m = family[familyOffset + 1u];
  let value = ${u===`none`?`p + 0.0`:`min(multiplyBySpatialCount(p, m), 1.0)`};
  adjusted[adjustedOffset + index] = select(getNaN(), value, isTestedBits(bitcast<u32>(p)));`})),m;let F=t(e,`${r}-sorted-keys`,`uint32`,f),I=t(e,`${r}-sorted-rows`,`uint32`,f),L=Math.ceil(f/b),R=Math.ceil(L/b),z=t(e,`${r}-scanned`,`float32`,f),B=t(e,`${r}-block-totals`,`float32`,L),V=u===`holm`,H=!V,U=`${h}
const ROWS: u32 = ${f}u;
const BLOCK_COUNT: u32 = ${L}u;
const BLOCK_CHUNK: u32 = ${R}u;
const REVERSE: bool = ${H};
const IDENTITY: f32 = ${V?`0.0`:`3.0e38`};
var<workgroup> scanValues: array<f32, ${b}>;

fn combine(left: f32, right: f32) -> f32 {
  return ${V?`max(left, right)`:`min(left, right)`};
}

// Raw step value of sorted rank r (rank k = r + 1) given tested count, family size m and c(m);
// IDENTITY beyond the tested rows.
fn getStepValue(r: u32, key: u32, tested: u32, m: u32, scale: f32) -> f32 {
  if (r >= tested) {
    return IDENTITY;
  }
  let p = bitcast<f32>(key);
  ${V?`return multiplyBySpatialCount(p, m - r);`:`return divideBySpatialCount(multiplyBySpatialCount(p, m), r + 1u) * scale;`}
}

// Hillis-Steele inclusive scan of scanValues across the workgroup. Every invocation must call it.
fn scanWorkgroup(localIndex: u32) {
  workgroupBarrier();
  for (var offset = 1u; offset < ${b}u; offset = offset * 2u) {
    var other = IDENTITY;
    if (localIndex >= offset) {
      other = scanValues[localIndex - offset];
    }
    let combined = combine(scanValues[localIndex], other);
    workgroupBarrier();
    scanValues[localIndex] = combined;
    workgroupBarrier();
  }
}`;return m.push(...new a({id:`${r}-sort`,keys:A,values:j,outputKeys:F,outputValues:I,keyBits:S}).getCommandNodes(e),s(e,{id:`${r}-block-scan`,operation:y,variant:`block-scan`,bindings:[{name:`sortedKeys`,view:F,type:`u32`,access:`read`},{name:`family`,view:O,type:`u32`,access:`read`},{name:`familyScale`,view:k,type:`f32`,access:`read`},{name:`scanned`,view:z,type:`f32`,access:`read_write`},{name:`blockTotals`,view:B,type:`f32`,access:`read_write`}],invocationCount:f,workgroupSize:b,guardIndex:!1,declarations:U,body:`// Scan position j; the sorted rank it reads is r.
  let j = index;
  var value = IDENTITY;
  if (j < ROWS) {
    let r = select(j, ROWS - 1u - j, REVERSE);
    value = getStepValue(r, sortedKeys[sortedKeysOffset + r], family[familyOffset], family[familyOffset + 1u], familyScale[familyScaleOffset]);
  }
  scanValues[localInvocationIndex] = value;
  scanWorkgroup(localInvocationIndex);
  if (j < ROWS) {
    scanned[scannedOffset + j] = scanValues[localInvocationIndex];
  }
  if (localInvocationIndex == 255u) {
    blockTotals[blockTotalsOffset + workgroupIndex] = scanValues[localInvocationIndex];
  }`})),L>1&&m.push(s(e,{id:`${r}-total-scan`,operation:y,variant:`total-scan`,bindings:[{name:`blockTotals`,view:B,type:`f32`,access:`read_write`}],invocationCount:b,workgroupSize:b,guardIndex:!1,declarations:U,body:`let begin = min(localInvocationIndex * BLOCK_CHUNK, BLOCK_COUNT);
  let end = min(begin + BLOCK_CHUNK, BLOCK_COUNT);
  var running = IDENTITY;
  for (var block = begin; block < end; block++) {
    running = combine(running, blockTotals[blockTotalsOffset + block]);
    blockTotals[blockTotalsOffset + block] = running;
  }
  scanValues[localInvocationIndex] = running;
  scanWorkgroup(localInvocationIndex);
  var prefix = IDENTITY;
  if (localInvocationIndex > 0u) {
    prefix = scanValues[localInvocationIndex - 1u];
  }
  for (var block = begin; block < end; block++) {
    blockTotals[blockTotalsOffset + block] = combine(blockTotals[blockTotalsOffset + block], prefix);
  }`})),m.push(s(e,{id:`${r}-scatter`,operation:y,variant:`scatter`,bindings:[{name:`sortedRows`,view:I,type:`u32`,access:`read`},{name:`family`,view:O,type:`u32`,access:`read`},{name:`scanned`,view:z,type:`f32`,access:`read`},{name:`blockTotals`,view:B,type:`f32`,access:`read`},{name:`adjusted`,view:i.output.adjustedPValues,type:`f32`,access:`read_write`}],invocationCount:f,declarations:`${g}
const ROWS: u32 = ${f}u;
const REVERSE: bool = ${H};
fn combine(left: f32, right: f32) -> f32 {
  return ${V?`max(left, right)`:`min(left, right)`};
}`,body:`let j = select(index, ROWS - 1u - index, REVERSE);
  var value = scanned[scannedOffset + j];
  let block = j / ${b}u;
  if (block > 0u) {
    value = combine(value, blockTotals[blockTotalsOffset + block - 1u]);
  }
  adjusted[adjustedOffset + sortedRows[sortedRowsOffset + index]] =
    select(getNaN(), min(value, 1.0), index < family[familyOffset]);`})),m}};export{_ as a,v as i,C as n,T as r,O as t};