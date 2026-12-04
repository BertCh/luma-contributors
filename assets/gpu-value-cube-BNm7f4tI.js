import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{n as r}from"./status-MPS6789t.js";import{a as i,c as a,i as o,r as s,s as c}from"./fixed-point-accumulator-UHrsJ1AF.js";import{C as l,N as u,O as d,_ as f,f as p,j as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as g}from"./wgsl-common-BKrfDSni.js";import{s as _,t as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as y,i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as x}from"./finite-mean-wgsl-BLGvSKXq.js";var S=`GPUValueCube`,C=4294967294,w=4294967295,T=256;function E(e){return p(e,12)}var D=class{id;props;rowCount;binCount;constructor(t){t=n(t,[`id`,`scaleMode`,`cellCount`,`periodCount`,`cells`,`periods`,`values`,`mask`,`output`]),e(t.id??`value-cube`,t.scaleMode===void 0||t.scaleMode===`shared`||t.scaleMode===`per-bin`,`scaleMode must be shared or per-bin; received ${t.scaleMode}`),t={...t,output:n(t.output,[`validCount`,`sum`,`mean`,`status`])},this.id=t.id??`value-cube`,t=Object.freeze({...t,output:Object.freeze({...n(t.output,[`validCount`,`sum`,`mean`,`status`]),status:t.output.status?n(t.output.status,[`invalidCount`]):void 0})}),this.props=t;let i=this.id,{cellCount:a,periodCount:o,cells:s,periods:c,values:l,mask:p,output:g}=t;f(i,`cellCount`,a,1,C),f(i,`periodCount`,o,1,C),this.binCount=a*o,d(i,`cellCount * periodCount`,this.binCount,C),m(s,[`uint32`],`${i} cells`),m(c,[`uint32`],`${i} periods`),m(l,[`float32`],`${i} values`),this.rowCount=s.length,f(i,`cells length`,this.rowCount,1,w),u(i,`periods`,c,this.rowCount),u(i,`values`,l,this.rowCount),p&&(m(p,[`uint32`],`${i} mask`),u(i,`mask`,p,this.rowCount)),e(i,!!(g.validCount||g.sum||g.mean),`output needs at least one of validCount, sum and mean`);for(let[e,t,n]of[[`validCount`,g.validCount,`uint32`],[`sum`,g.sum,`float32`],[`mean`,g.mean,`float32`]])t&&(m(t,[n],`${i} output.${e}`),u(i,`output.${e}`,t,this.binCount));r(i,{invalidCount:g.status?.invalidCount});let _=this.getOutputViews();h(i,_,this.getInputViews());{let e={validCount:g.validCount,sum:g.sum,mean:g.mean,invalidCount:g.status?.invalidCount},n=t.scaleMode===`per-bin`?[]:[[g.validCount,g.status?.invalidCount],...g.mean?[[g.validCount,g.mean]]:[]];b(i,e,{separateDispatches:!0});for(let e of n)b(i,Object.fromEntries(e.map((e,t)=>[String(t),e])))}}getCommandNodes(e){let{props:n,id:r,rowCount:u,binCount:f}=this,{cells:p,periods:m,values:h,mask:b,output:C,cellCount:w,periodCount:E}=n;y(e,r,Object.fromEntries([...this.getInputViews(),...this.getOutputViews()].map((e,t)=>[`view[${t}]`,e]))),d(r,`fixed-point scratch byteLength`,f*3*4,e.device.limits.maxBufferSize),l(e.device,r,`fixed-point sums`,f*3*4,`reduce cellCount * periodCount`);let D=(n.scaleMode===`per-bin`?void 0:C.validCount)??t(e,`${r}-internal-counts`,`uint32`,f),O=C.sum,k=t(e,`${r}-scale`,`uint32`,n.scaleMode===`per-bin`?f:1),A=t(e,`${r}-fixed-point`,`uint32`,f*3),j=C.status?.invalidCount,M={CELL_COUNT:w,PERIOD_COUNT:E},N=`override CELL_COUNT: u32;
override PERIOD_COUNT: u32;
fn isRowBinned(cell: u32, period: u32, value: f32) -> bool {
  return cell < CELL_COUNT && period < PERIOD_COUNT && ((bitcast<u32>(value) >> 23u) & 0xffu) != 0xffu;
}`,P=b?`mask[maskOffset + index] != 0u`:`true`,F=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),I=[F(`cells`,p,`u32`),F(`periods`,m,`u32`),F(`values`,h,`f32`),...b?[F(`mask`,b,`u32`)]:[]],L=[v(e,{id:`${r}-clear-scale`,operation:S,view:k,type:`u32`,value:`0u`}),o(e,{id:`${r}-clear-words`,operation:S,words:A})];return L.push(v(e,{id:`${r}-clear-counts`,operation:S,view:D,type:`u32`,value:`0u`})),j&&L.push(v(e,{id:`${r}-clear-invalid-count`,operation:S,view:j,componentCount:1,type:`u32`,value:`0u`})),L.push(_(e,{id:`${r}-scale-pass`,operation:S,variant:`scale`,bindings:[...I,{name:`scale`,view:k,type:`atomic<u32>`,access:`read_write`},...n.scaleMode===`per-bin`?[{name:`binCounts`,view:D,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:u,workgroupSize:T,guardIndex:!1,declarations:`${N}
${s}
var<workgroup> workgroupExponentBits: atomic<u32>;`,constants:M,body:n.scaleMode===`per-bin`?`if (index < INVOCATION_COUNT) {
    let cell = cells[cellsOffset + index];
    let period = periods[periodsOffset + index];
    let value = values[valuesOffset + index];
    if (${P} && isRowBinned(cell, period, value)) {
      atomicAdd(&binCounts[binCountsOffset + cell * PERIOD_COUNT + period], 1u);
      atomicMax(&scale[scaleOffset + cell * PERIOD_COUNT + period], getFixedPointExponentBits(value));
    }
  }`:`if (localInvocationIndex == 0u) {
    atomicStore(&workgroupExponentBits, 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let period = periods[periodsOffset + index];
    let value = values[valuesOffset + index];
    if (period != 0xffffffffu && ${P} && isRowBinned(cells[cellsOffset + index], period, value)) {
      let exponentBits = getFixedPointExponentBits(value);
      if (exponentBits != 0u) {
        atomicMax(&workgroupExponentBits, exponentBits);
      }
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let workgroupMaximum = atomicLoad(&workgroupExponentBits);
    if (workgroupMaximum != 0u) {
      atomicMax(&scale[scaleOffset], workgroupMaximum);
    }
  }`}),_(e,{id:`${r}-accumulate`,operation:S,variant:`accumulate`,bindings:[...I,F(`scale`,k,`u32`),{name:`countsOut`,view:D,type:`atomic<u32>`,access:`read_write`},{name:`fixedWords`,view:A,type:`atomic<u32>`,access:`read_write`},...j?[{name:`invalidCountOut`,view:j,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:u,declarations:`${N}
override FIXED_POINT_HEADROOM_BITS: u32;
${s}
${c(`fixedWords`)}`,constants:{...M,FIXED_POINT_HEADROOM_BITS:a(u)},body:`let period = periods[periodsOffset + index];
  if (period == 0xffffffffu || !(${P})) {
    return;
  }
  let cell = cells[cellsOffset + index];
  let value = values[valuesOffset + index];
  if (!isRowBinned(cell, period, value)) {${j?`
    atomicAdd(&invalidCountOut[invalidCountOutOffset], 1u);`:``}
    return;
  }
  let bin = cell * PERIOD_COUNT + period;
  let unitExponent = getFixedPointUnitExponent(scale[scaleOffset${n.scaleMode===`per-bin`?` + bin`:``}], ${n.scaleMode===`per-bin`?`firstLeadingBit(max(atomicLoad(&countsOut[countsOutOffset + bin]), 1u)) + 1u`:`FIXED_POINT_HEADROOM_BITS`});
  ${n.scaleMode===`per-bin`?``:`atomicAdd(&countsOut[countsOutOffset + bin], 1u);`}
  addFixedPointToFixedWords(bin, quantizeFixedPoint(value, unitExponent));`})),O&&n.scaleMode===`per-bin`?L.push(_(e,{id:`${r}-decode`,operation:S,variant:`per-bin-decode`,invocationCount:f,bindings:[F(`binCounts`,D,`u32`),F(`fixedWords`,A,`u32`),F(`scale`,k,`u32`),{name:`sumsOut`,view:O,type:`f32`,access:`read_write`}],declarations:s,body:`let base = fixedWordsOffset + 3u * index;
  let unitExponent = getFixedPointUnitExponent(scale[scaleOffset + index], firstLeadingBit(max(binCounts[binCountsOffset + index], 1u)) + 1u);
  sumsOut[sumsOutOffset + index] = getFixedPointFloat(vec3<u32>(fixedWords[base], fixedWords[base + 1u], fixedWords[base + 2u]), unitExponent);`})):O&&L.push(i(e,{id:`${r}-decode`,operation:S,words:A,scale:k,maximumTermCount:u,scaleMode:n.scaleMode===`per-bin`?`per-cell`:`shared`,output:O})),C.mean&&L.push(_(e,{id:`${r}-means`,operation:S,variant:`means`,bindings:[{name:`countsIn`,view:D,type:`u32`,access:`read_write`},{name:`meansOut`,view:C.mean,type:`f32`,access:`read_write`},{name:`fixedWords`,view:A,type:`u32`,access:`read`},{name:`scale`,view:k,type:`u32`,access:`read`}],invocationCount:f,declarations:`${g}
override FIXED_POINT_HEADROOM_BITS: u32;
${s}
${x}`,constants:{FIXED_POINT_HEADROOM_BITS:a(u)},body:`let count = countsIn[countsInOffset + index];
  let base = fixedWordsOffset + index * 3u;
  let words = vec3<u32>(fixedWords[base], fixedWords[base + 1u], fixedWords[base + 2u]);
  let unitExponent = getFixedPointUnitExponent(scale[scaleOffset${n.scaleMode===`per-bin`?` + index`:``}], ${n.scaleMode===`per-bin`?`firstLeadingBit(max(count, 1u)) + 1u`:`FIXED_POINT_HEADROOM_BITS`});
  meansOut[meansOutOffset + index] = getFiniteFixedPointMean(words, unitExponent, count);`})),n.scaleMode===`per-bin`&&C.validCount&&L.push(_(e,{id:`${r}-publish-counts`,operation:S,variant:`counts`,invocationCount:f,bindings:[F(`countsIn`,D,`u32`),{name:`countsOut`,view:C.validCount,type:`u32`,access:`read_write`}],body:`countsOut[countsOutOffset + index] = countsIn[countsInOffset + index];`})),L}getInputViews(){let{cells:e,periods:t,values:n,mask:r}=this.props;return[e,t,n,r].filter(e=>!!e)}getOutputViews(){let{output:e}=this.props;return[e.validCount,e.sum,e.mean,e.status?.invalidCount].filter(e=>!!e)}};export{E as n,D as t};