import{r as e}from"./raster-storage-preflight-7PdhsIKy.js";import{_ as t,l as n,x as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as i,c as a,d as o,g as s,i as c,r as l}from"./raster-band-utils-CSuUYOxG.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as d}from"./raster-grid-metadata-DO6MhI3g.js";import{a as f,i as p,o as m,r as h,s as g}from"./raster-expansion-utils-Cvwnu3CN.js";import{n as _}from"./construction-snapshot-DoJVhTks.js";var v=8,y=class{id;props;requiredHalo;constructor(e){let n=_(e,[`id`,`grid`,`input`,`radius`,`quantile`,`borderMode`,`noDataPolicy`,`output`]),o={...n,input:a(n.input),grid:d(n.grid),output:_(n.output,[`values`,`validity`,`changed`])};this.id=o.id??`raster-rank-filter`,s(this.id,`borderMode`,o.borderMode??`clamp`,[`clamp`,`nodata`]),s(this.id,`noDataPolicy`,o.noDataPolicy??`propagate`,[`propagate`,`ignore`]),this.props=o,i(this.id,o.input,o.grid),p(this.id,`input`,o.input),m(this.id,o,{"output.values":[`float32`],"output.validity":[`uint32`],"output.changed":[`uint32`]},[`output.changed`]);let c=g(this.id,o.grid,l(o.input),Object.values(o.output));for(let[e,t]of Object.entries(o.output))h(t,c,this.id,`output.${e}`);t(this.id,`radius`,o.radius,0,v),this.requiredHalo=o.radius,r(this.id,`quantile`,o.quantile??.5,0,1)}getCommandNodes(t){let r=this.props,i=r.grid.width*r.grid.height;e(t,this.id,[...l(r.input),...n(r.output)],{"canonical band planes":i*4});let{id:a,props:s}=this,{grid:d,output:p}=s;o(a,t,s.input,[]),f(a,t,[...l(s.input),...Object.values(p)]);let m=c(t,a,s.input,d,!0);return[...m.nodes,u(t,{id:a,operation:`GPURasterRankFilter`,invocationCount:d.width*d.height,bindings:[{name:`source`,view:m.band.storage.values,type:`f32`,access:`read`},{name:`sourceValidity`,view:m.band.validity,type:`u32`,access:`read`},{name:`values`,view:p.values,type:`f32`,access:`read_write`},{name:`validity`,view:p.validity,type:`u32`,access:`read_write`},...p.changed?[{name:`changed`,view:p.changed,type:`u32`,access:`read_write`}]:[]],body:`var samples: array<f32, ${(2*s.radius+1)**2}>; var sampleCount = 0u;
var valid = sourceValidity[sourceValidityOffset + index] != 0u;
for (var rowOffset = -${s.radius}; rowOffset <= ${s.radius}; rowOffset++) {
 for (var columnOffset = -${s.radius}; columnOffset <= ${s.radius}; columnOffset++) {
  var column = i32(index % ${d.width}u) + columnOffset; var row = i32(index / ${d.width}u) + rowOffset;
  if (column < 0 || row < 0 || column >= ${d.width} || row >= ${d.height}) {
   ${s.borderMode===`nodata`?`${s.noDataPolicy===`ignore`?``:`valid = false;`} continue;`:`column = clamp(column, 0, ${d.width-1}); row = clamp(row, 0, ${d.height-1});`}
  }
  let sampleIndex = u32(row) * ${d.width}u + u32(column);
  if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { ${s.noDataPolicy===`ignore`?``:`valid = false;`} continue; }
  let value = source[sourceOffset + sampleIndex]; var insertion = sampleCount;
  loop { if (insertion == 0u || samples[insertion-1u] <= value) { break; } samples[insertion] = samples[insertion-1u]; insertion--; }
  samples[insertion] = value; sampleCount++;
 }
}
valid = valid && sampleCount > 0u;
var result = bitcast<f32>(0x7fc00000u | (index & 0u));
if (valid) { result = samples[min(u32(floor(${(s.quantile??.5).toFixed(9)} * f32(sampleCount))), sampleCount-1u)]; }
values[valuesOffset+index] = result; validity[validityOffset+index] = u32(valid);
${p.changed?`changed[changedOffset+index] = u32(valid && result != source[sourceOffset+index]);`:``}`})]}};export{y as t};