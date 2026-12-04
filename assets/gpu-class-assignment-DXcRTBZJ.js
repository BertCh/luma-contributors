import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,t as n}from"./graph-chunk-groups-Dy8Uitqd.js";import{v as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{j as a,u as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,i as u,o as d,r as f}from"./graph-chunk-dispatch-DLy3DHz3.js";var p=`GPUClassAssignment`,m=256,h=4294967295,g=class{id;props;classifiedValues;estimatedCommandNodeCount;chunkPlan;constructor(t){t={...t};let n=t.id??`class-assignment`;this.id=n;let i=[`id`,`values`,`breaks`,`classCount`,`mask`,`intervalClosure`,`output`];for(let r of Object.keys(t))e(n,i.includes(r),`unknown prop ${r}; accepted keys: ${i.join(`, `)}`);this.props=t,this.classifiedValues={classes:this.props.output,mask:this.props.mask,classCount:t.classCount};let l=t.intervalClosure??`left`;e(n,l===`left`||l===`right`,`intervalClosure must be 'left' or 'right'`);for(let e of o(t.values))a(e,[`float32`],`${n} values`);a(t.breaks,[`float32`],`${n} breaks`),r(t.classCount,`${n} classCount`);for(let e of o(t.output))r(e,`${n} output`);if(t.classCount.length<1)throw Error(`${n} classCount must hold one row`);if(t.breaks.length<2)throw Error(`${n} breaks must hold at least two rows`);if(t.output.length!==t.values.length)throw Error(`${n} output length must equal values length`);if(t.mask){for(let e of o(t.mask))r(e,`${n} mask`);if(t.mask.length!==t.values.length)throw Error(`${n} mask length must equal values length`)}c(n,[t.output],[t.values,t.breaks,t.classCount,t.mask]),u(n,{output:t.output}),this.chunkPlan=f(n,{values:t.values,mask:t.mask,output:t.output}),this.estimatedCommandNodeCount=this.chunkPlan.nonemptyChunkCount,s(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:a,chunkPlan:o}=this,{breaks:s,classCount:c,mask:u}=a;d(e,r,o),l(e,r,{breaks:s,classCount:c}),t(e,r,4+Number(!!u),m);for(let t of o.chunks)t.length>0&&i(r,t.length,m,e.device.limits.maxComputeWorkgroupsPerDimension);let f=a.intervalClosure===`right`,g=f?`breaks[breaksOffset + edge] < value`:`breaks[breaksOffset + edge] <= value`;return[...o.chunks.filter(e=>e.length>0).map(t=>n(e,{id:`${r}-assign-chunk-${t.chunkIndex}`,operation:p,...f?{variant:`right-closed`}:{},bindings:[{name:`values`,view:t.views.values,type:`f32`,access:`read`},{name:`breaks`,view:s,type:`f32`,access:`read`},{name:`classCount`,view:c,type:`u32`,access:`read`},...u?[{name:`mask`,view:t.views.mask,type:`u32`,access:`read`}]:[],{name:`output`,view:t.views.output,type:`u32`,access:`read_write`}],invocationCount:t.length,workgroupSize:m,body:`if (index >= getChunkParameter(1u)) { return; }
  let valuesBase = arrayLength(&values) - getChunkParameter(1u);
  let outputBase = arrayLength(&output) - getChunkParameter(1u);
  ${u?`let maskBase = arrayLength(&mask) - getChunkParameter(1u);`:``}
  let value = values[valuesBase + index];
  let count = min(classCount[classCountOffset], arrayLength(&breaks) - breaksOffset - 1u);
  var assigned = ${h}u;
  // WGSL gives no NaN guarantees to comparisons, so test the exponent and mantissa bits.
  let isNaN = (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;
  if (count > 0u && !isNaN && ${u?`mask[maskBase + index] != 0u`:`true`}) {
    var below = 0u;
    for (var edge = 1u; edge < count; edge++) {
      if (${g}) {
        below++;
      }
    }
    assigned = below;
  }
  output[outputBase + index] = assigned;`}))]}};export{h as n,g as t};