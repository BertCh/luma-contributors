import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{n as i}from"./point-neighbor-grid-index-VRPoS6gn.js";import{p as a}from"./wgsl-common-BKrfDSni.js";import{n as o}from"./spatial-analysis-packed-kernel-DJjak8tZ.js";import{C as s,F as c,_ as l,g as u,h as d,u as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as h}from"./recipe-utils-DY_eMIKQ.js";function g(t,r,i,a,s){let l={},h=(t,n)=>{if(t&&typeof t==`object`){if(u(t)||d(t))l[n]=t;else{e(r,!(`buffer`in t&&(`format`in t||`byteOffset`in t)||`data`in t&&`chunks`in t),`${n} must be a complete public graph data or vector view; received malformed view-shaped output`);for(let[e,r]of Object.entries(t))h(r,`${n}.${e}`)}}};if(h(a,`output`),o(t,r,l),p(t,r,{...i,...l}),s){let t=e=>e.buffer.defaultBuffer?c(e.buffer.defaultBuffer):e.buffer,n=Object.entries(l).flatMap(([e,t])=>f(t).map(t=>({name:e,view:t})));for(let[a,{name:o,view:s}]of n.entries()){if(s.length===0)continue;let c=s.byteOffset+(s.length-1)*s.byteStride+s.rowByteLength,l=[...n.slice(a+1),...Object.entries(i).flatMap(([e,t])=>t?f(t).map(t=>({name:e,view:t})):[])];for(let n of l){if(n.view.length===0||t(s)!==t(n.view))continue;let i=n.view.byteOffset+(n.view.length-1)*n.view.byteStride+n.view.rowByteLength;e(r,s.byteOffset>=i||n.view.byteOffset>=c,`${o} and ${n.name} logical byte ranges must not overlap`)}}for(let e of s){let t=Object.fromEntries(e.filter(e=>l[e]).map(e=>[e,l[e]]));m(r,t);for(let[n,a]of Object.entries(t))for(let t of e)i[t]&&m(r,{[n]:a,[t]:i[t]})}return}m(r,l);let g=e=>e.buffer.defaultBuffer?c(e.buffer.defaultBuffer):e.buffer;for(let t of Object.values(l).flatMap(e=>f(e))){let a=n(t);for(let o of Object.values(i).flatMap(e=>e?f(e):[])){if(g(t)!==g(o))continue;let i=n(o);e(r,a.offset>=i.offset+i.size||i.offset>=a.offset+a.size,`output aligned binding ranges must not overlap inputs`)}}}function _(e,t,n,r,i){s(e,t,n,r,i),l(t,`${n} allocation byteLength (maxBufferSize)`,r,0,e.limits.maxBufferSize)}var v=256,y=4;function b(e){let t=Math.min(v,Math.max(1,Math.ceil(Math.sqrt(e)))),n=y+t*t+1;return{dimension:t,rowOffset:n,byteLength:(n+e)*4}}function x(e,n){let{id:o,positions:s}=n,c=s.length,{dimension:l,rowOffset:u}=b(c),d=l*l;g(e,o,{positions:s,count:n.count},[]),_(e.device,o,`point grid`,(u+c)*4,`reduce positions length`),_(e.device,o,`positions`,c*8,`reduce positions length`);let f=[`minimum-x`,`minimum-y`,`maximum-x`,`maximum-y`].map(n=>t(e,`${o}-${n}-values`,`float32`,c)),p=f.map((n,r)=>t(e,`${o}-extent-${r}`,`float32`,1));e.add(h(e,{id:`${o}-coordinates`,operation:o,invocationCount:c,declarations:a,bindings:[{name:`positions`,view:s,type:`f32`,access:`read`},...n.count?[{name:`count`,view:n.count,type:`u32`,access:`read`}]:[],...f.map((e,t)=>({name:`coordinate${t}`,view:e,type:`f32`,access:`read_write`}))],body:`let horizontal=positions[positionsOffset+2u*index];
let vertical=positions[positionsOffset+2u*index+1u];
let valid=isFiniteValue(horizontal)&&isFiniteValue(vertical)${n.count?`&&index<count[countOffset]`:``};
coordinate0[coordinate0Offset+index]=select(3.402823e38,horizontal,valid);
coordinate1[coordinate1Offset+index]=select(3.402823e38,vertical,valid);
coordinate2[coordinate2Offset+index]=select(-3.402823e38,horizontal,valid);
coordinate3[coordinate3Offset+index]=select(-3.402823e38,vertical,valid);`})),f.forEach((t,n)=>e.add(new r({id:`${o}-extent-reduction-${n}`,input:t,output:p[n],operation:n<2?`min`:`max`}).getCommandNodes(e)));let m=t(e,`${o}-packed`,`uint32`,u+c);e.add(h(e,{id:`${o}-bounds`,operation:o,invocationCount:1,bindings:[...p.map((e,t)=>({name:`extent${t}`,view:e,type:`f32`,access:`read`})),{name:`pointGrid`,view:m,type:`u32`,access:`read_write`}],body:`let lower=vec2<f32>(extent0[extent0Offset],extent1[extent1Offset]);
let upper=vec2<f32>(extent2[extent2Offset],extent3[extent3Offset]);
let populated=all(lower<=upper);
let minimum=select(vec2<f32>(0.0),lower,populated);
let span=select(vec2<f32>(1.0),max(0.5*upper-0.5*lower,vec2<f32>(1.0e-20)),populated);
pointGrid[pointGridOffset]=bitcast<u32>(minimum.x);
pointGrid[pointGridOffset+1u]=bitcast<u32>(minimum.y);
pointGrid[pointGridOffset+2u]=bitcast<u32>(span.x);
pointGrid[pointGridOffset+3u]=bitcast<u32>(span.y);`}));let v={dimension:l,rowOffset:u,data:m},x=t(e,`${o}-cell-keys`,`uint32`,c),C=t(e,`${o}-source-rows`,`uint32`,c);e.add(h(e,{id:`${o}-keys`,operation:o,invocationCount:c,declarations:a+S(v),bindings:[{name:`positions`,view:s,type:`f32`,access:`read`},...n.count?[{name:`count`,view:n.count,type:`u32`,access:`read`}]:[],{name:`pointGrid`,view:m,type:`u32`,access:`read`},{name:`keys`,view:x,type:`u32`,access:`read_write`},{name:`rows`,view:C,type:`u32`,access:`read_write`}],body:`let point=vec2<f32>(positions[positionsOffset+2u*index],positions[positionsOffset+2u*index+1u]);
let valid=isFiniteValue(point.x)&&isFiniteValue(point.y)${n.count?`&&index<count[countOffset]`:``};
let cell=getUrbanPointGridCell(point);
keys[keysOffset+index]=select(${d}u,u32(cell.y)*${l}u+u32(cell.x),valid);
rows[rowsOffset+index]=index;`}));let w=i(e,{id:o,rowCount:c,cellKeys:x,sourceRows:C,cellCount:d});return e.add(w.nodes),e.add(h(e,{id:`${o}-pack`,operation:o,invocationCount:Math.max(c,d+1),bindings:[{name:`offsets`,view:w.cellOffsets,type:`u32`,access:`read`},{name:`rows`,view:w.sortedRows,type:`u32`,access:`read`},{name:`pointGrid`,view:m,type:`u32`,access:`read_write`}],body:`if(index<${d+1}u){pointGrid[pointGridOffset+${y}u+index]=offsets[offsetsOffset+index];}
if(index<${c}u){pointGrid[pointGridOffset+${u}u+index]=rows[rowsOffset+index];}`})),v}function S(e){return`
fn getUrbanPointGridMinimum()->vec2<f32>{return vec2<f32>(bitcast<f32>(pointGrid[pointGridOffset]),bitcast<f32>(pointGrid[pointGridOffset+1u]));}
fn getUrbanPointGridHalfSpan()->vec2<f32>{return vec2<f32>(bitcast<f32>(pointGrid[pointGridOffset+2u]),bitcast<f32>(pointGrid[pointGridOffset+3u]));}
fn getUrbanPointGridCell(point:vec2<f32>)->vec2<i32>{
 let unit=(0.5*point-0.5*getUrbanPointGridMinimum())/getUrbanPointGridHalfSpan();
 return vec2<i32>(clamp(floor(unit*${e.dimension}.0),vec2<f32>(0.0),vec2<f32>(${e.dimension-1}.0)));
}
fn getUrbanPointGridStart(cell:vec2<i32>)->u32{return pointGrid[pointGridOffset+${y}u+u32(cell.y)*${e.dimension}u+u32(cell.x)];}
fn getUrbanPointGridEnd(cell:vec2<i32>)->u32{return pointGrid[pointGridOffset+5u+u32(cell.y)*${e.dimension}u+u32(cell.x)];}
fn getUrbanPointGridRow(slot:u32)->u32{return pointGrid[pointGridOffset+${e.rowOffset}u+slot];}
`}function C(e,t,n,r,i,a=``){return`let gridLower=max(vec2<i32>(0),getUrbanPointGridCell(${t}-vec2<f32>(${n}))-vec2<i32>(1));
let gridUpper=min(vec2<i32>(${e.dimension-1}),getUrbanPointGridCell(${t}+vec2<f32>(${n}))+vec2<i32>(1));
for(var gridRow=gridLower.y;gridRow<=gridUpper.y;gridRow++){
 for(var gridColumn=gridLower.x;gridColumn<=gridUpper.x;gridColumn++){
  let gridCell=vec2<i32>(gridColumn,gridRow);
  for(var gridSlot=getUrbanPointGridStart(gridCell);gridSlot<getUrbanPointGridEnd(gridCell);gridSlot++){
   ${a}
   let ${r}=getUrbanPointGridRow(gridSlot);
   ${i}
  }
 }
}`}function w(e,t){return`let gridCenter=getUrbanPointGridCell(site);
for(var gridRadius=0;gridRadius<${e.dimension};gridRadius++){
 let gridLower=max(vec2<i32>(0),gridCenter-vec2<i32>(gridRadius));
 let gridUpper=min(vec2<i32>(${e.dimension-1}),gridCenter+vec2<i32>(gridRadius));
 for(var gridRow=gridLower.y;gridRow<=gridUpper.y;gridRow++){
  for(var gridColumn=gridLower.x;gridColumn<=gridUpper.x;gridColumn++){
   let gridCell=vec2<i32>(gridColumn,gridRow);
   if(max(abs(gridCell.x-gridCenter.x),abs(gridCell.y-gridCenter.y))!=gridRadius||size==0u){continue;}
   var maximumSquared=0.0;
   for(var vertex=0u;vertex<size;vertex++){let offset=polygon[vertex]-site;maximumSquared=max(maximumSquared,dot(offset,offset));}
   // Work in half-distances to avoid overflowing the extent subtraction.
   let halfSpan=getUrbanPointGridHalfSpan();
   let lower=(0.5*getUrbanPointGridMinimum()-0.5*site)+halfSpan*(vec2<f32>(gridCell)/${e.dimension}.0);
   let upper=lower+halfSpan/${e.dimension}.0;
   // Coordinate-scale rounding slack makes pruning conservative at grid boundaries.
   let slack=1.0e-5*(abs(site)+abs(getUrbanPointGridMinimum())+halfSpan)+vec2<f32>(1.0e-10);
   let separation=max(vec2<f32>(0.0),max(lower,-upper)-slack);
   if(dot(separation,separation)>maximumSquared*(1.0+1.0e-5)){continue;}
   for(var gridSlot=getUrbanPointGridStart(gridCell);gridSlot<getUrbanPointGridEnd(gridCell);gridSlot++){
    let other=getUrbanPointGridRow(gridSlot);
    ${t}
   }
  }
 }
}`}export{w as a,b as i,S as n,g as o,C as r,_ as s,x as t};