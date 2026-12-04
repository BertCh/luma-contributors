import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-sort-DJW-ayr2.js";import{d as r,f as i,i as a,r as o}from"./raster-band-utils-CSuUYOxG.js";import{D as s,O as c,j as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as d}from"./raster-spill-wgsl-BGoca3tl.js";import{a as f}from"./raster-grid-metadata-DO6MhI3g.js";import{r as p}from"./parallel-merge-tree-Btuof_LX.js";import{n as m}from"./define-run-CmSjKmXo.js";import{a as h,d as g,g as _,h as v,n as y,r as b}from"./terrain-CcCFv0Z5.js";import{Q as x}from"./entry-preview-BpX85BBF.js";function S(e,t){let n=t.width*t.height,r=n*5,i=`${d(t.width,t.height)}
const CELL_COUNT: u32 = ${n}u;`,{nodes:a,parents:o,children:s,createWordView:c,appendKernel:l,appendJumpNodes:u}=p(e,{id:`${t.id}-tree`,operation:`GPUTerrainPeakProminence`,nodeCount:r,edgeCount:n*4,edgeBindings:[{name:`keys`,view:t.sortedKeys,type:`u32`,access:`read`},{name:`edges`,view:t.sortedEdges,type:`u32`,access:`read`}],declarations:i,edgeBody:`if (keys[keysOffset + index] == 0u) { return; }
  let edge = edges[edgesOffset + index];
  let firstEndpoint = edge / 4u;
  let secondEndpoint = getSpillNeighbor(firstEndpoint, edge % 4u);
  let node = CELL_COUNT + index;`}),f=c(`elders`,r);return l(`elders-init`,r,[{name:`values`,view:t.values,type:`f32`,access:`read`},{name:`validity`,view:t.validity,type:`u32`,access:`read`},{name:`elders`,view:f,type:`u32`,access:`read_write`}],`var elder = NONE;
  if (index < CELL_COUNT) {
    if (validity[validityOffset + index] != 0u && isFiniteValue(values[valuesOffset + index])) {
      elder = index;
    }
  }
  elders[eldersOffset + index] = elder;`,i),u(`elders`,r,1,Math.ceil(Math.log2(r))+1,o,`
  var ancestor = table[tableOffset + index];
  let candidate = atomicLoad(&elders[eldersOffset + index]);
  if (ancestor != NONE) {
    if (candidate != NONE) {
      var previous = atomicLoad(&elders[eldersOffset + ancestor]);
      loop {
        if (previous != NONE) {
          let previousHeight = values[valuesOffset + previous];
          let candidateHeight = values[valuesOffset + candidate];
          if (previousHeight > candidateHeight || (previousHeight == candidateHeight && previous <= candidate)) { break; }
        }
        let exchange = atomicCompareExchangeWeak(&elders[eldersOffset + ancestor], previous, candidate);
        if (exchange.exchanged) { break; }
        previous = exchange.old_value;
      }
    }
    ancestor = table[tableOffset + ancestor];
  }
  scratch[scratchOffset + index] = ancestor;
  if (ancestor != NONE) { atomicOr(&pending[pendingOffset], 1u); }
  `,``,[{name:`elders`,view:f,type:`atomic<u32>`,access:`read_write`},{name:`values`,view:t.values,type:`f32`,access:`read`}]),l(`record`,n*4,[{name:`children`,view:s,type:`u32`,access:`read`},{name:`elders`,view:f,type:`u32`,access:`read`},{name:`values`,view:t.values,type:`f32`,access:`read`},{name:`keys`,view:t.sortedKeys,type:`u32`,access:`read`},{name:`result`,view:t.result,type:`u32`,access:`read_write`}],`let node = CELL_COUNT + index;
  let first = children[childrenOffset + node * 2u];
  let second = children[childrenOffset + node * 2u + 1u];
  // A cycle edge has one child and creates no death in the join tree.
  if (first == NONE || first == second) { return; }
  let firstPeak = elders[eldersOffset + first];
  let secondPeak = elders[eldersOffset + second];
  let firstHeight = values[valuesOffset + firstPeak];
  let secondHeight = values[valuesOffset + secondPeak];
  let firstWins = firstHeight > secondHeight || (firstHeight == secondHeight && firstPeak < secondPeak);
  let winner = select(secondPeak, firstPeak, firstWins);
  let loser = select(firstPeak, secondPeak, firstWins);
  // Each leaf loses at exactly one binary merge, so these writes are disjoint.
  result[resultOffset + loser] = getSpillValueBits(keys[keysOffset + index]);
  result[resultOffset + CELL_COUNT + loser] = winner;`,i),a}var C=`GPUTerrainPeakProminence`;function w(e){return Math.min(429496729,Math.floor(e.limits.maxStorageBufferBindingSize/40))}var T=class{id;props;constructor(t){this.id=t.id??`terrain-peak-prominence`,this.props=t;let n=f(this.id,t.grid);for(let[r,i,a]of[[`prominence`,t.output.prominence,`float32`],[`keySaddle`,t.output.keySaddle,`float32`],[`parentPeak`,t.output.parentPeak,`uint32`]])i&&(l(i,[a],`${this.id} ${r}`),e(this.id,i.length===n,`${r} must have one element per raster cell (${n})`));i(this.id,Object.values(t.output),o(t.elevation))}getCommandNodes(e){let{id:i,props:o}=this,{width:l,height:f}=o.grid,p=l*f;c(i,`grid cells`,p,w(e.device)),r(i,e,o.elevation,[]),s(i,e,Object.values(o.output));let m=a(e,i,o.elevation,o.grid,!0),h=t(e,`${i}-edge-keys`,`uint32`,p*4),g=t(e,`${i}-edges`,`uint32`,p*4),_=t(e,`${i}-sorted-keys`,`uint32`,p*4),v=t(e,`${i}-sorted-edges`,`uint32`,p*4),y=t(e,`${i}-result`,`uint32`,p*2),b=`${d(l,f)}\nconst CELL_COUNT: u32 = ${p}u;`,x=[...m.nodes,u(e,{id:`${i}-initialize`,operation:C,bindings:[{name:`values`,view:m.band.storage.values,type:`f32`,access:`read`},{name:`validity`,view:m.band.validity,type:`u32`,access:`read`},{name:`result`,view:y,type:`u32`,access:`read_write`}],invocationCount:p,declarations:b,body:`let valid = validity[validityOffset + index] != 0u && isFiniteValue(values[valuesOffset + index]);
          result[resultOffset + index] = select(0x7fc00000u, 0xff800000u, valid);
          result[resultOffset + CELL_COUNT + index] = 0xffffffffu;`}),u(e,{id:`${i}-spill-edges`,operation:C,bindings:[{name:`values`,view:m.band.storage.values,type:`f32`,access:`read`},{name:`validity`,view:m.band.validity,type:`u32`,access:`read`},{name:`keys`,view:h,type:`u32`,access:`read_write`},{name:`edges`,view:g,type:`u32`,access:`read_write`}],invocationCount:p*4,declarations:b,body:`let cell = index / 4u;
          let neighbor = getSpillNeighbor(cell, index % 4u);
          var key = 0u;
          if (neighbor != SPILL_NONE && validity[validityOffset + cell] != 0u && validity[validityOffset + neighbor] != 0u) {
            let first = values[valuesOffset + cell]; let second = values[valuesOffset + neighbor];
            if (isFiniteValue(first) && isFiniteValue(second)) {
              // Normalize signed zero so equal numerical saddles have one stable key.
              let saddle = min(first, second);
              key = getSpillKey(select(saddle, 0.0, saddle == 0.0));
            }
          }
          keys[keysOffset + index] = key; edges[edgesOffset + index] = index;`}),...new n({id:`${i}-sort`,keys:h,values:g,outputKeys:_,outputValues:v,direction:`descending`,algorithm:`radix`}).getCommandNodes(e),...S(e,{id:i,width:l,height:f,values:m.band.storage.values,validity:m.band.validity,sortedKeys:_,sortedEdges:v,result:y})];return x.push(u(e,{id:`${i}-publish`,operation:C,bindings:[{name:`values`,view:m.band.storage.values,type:`f32`,access:`read`},{name:`result`,view:y,type:`u32`,access:`read`},{name:`prominence`,view:o.output.prominence,type:`f32`,access:`read_write`},...o.output.keySaddle?[{name:`saddle`,view:o.output.keySaddle,type:`f32`,access:`read_write`}]:[],...o.output.parentPeak?[{name:`parent`,view:o.output.parentPeak,type:`u32`,access:`read_write`}]:[]],invocationCount:p,declarations:b,body:`let saddleBits = result[resultOffset + index];
        var prominenceBits = 0x7fc00000u;
        if (saddleBits == 0xff800000u) { prominenceBits = 0x7f800000u; }
        else if (saddleBits != 0x7fc00000u) { prominenceBits = bitcast<u32>(values[valuesOffset + index] - bitcast<f32>(saddleBits)); }
        prominence[prominenceOffset + index] = bitcast<f32>(prominenceBits);
        ${o.output.keySaddle?`saddle[saddleOffset + index] = bitcast<f32>(saddleBits);`:``}
        ${o.output.parentPeak?`parent[parentOffset + index] = result[resultOffset + CELL_COUNT + index];`:``}`})),x}},E=m({parameters:x,caption:`Elevation in; prominence and key saddle height at every peak out.`,createInputs:async e=>{let{random:t}=e,n=await h(e,28);return{...n,noise:Float32Array.from(n.elevation,()=>t()),centers:b(n)}},build(e,t){let{grid:n,band:r,elevation:i,cellCount:a}=v(e,t),o=e.upload(`centers`,`float32x2`,t.centers),s=e.allocate(`prominence`,`float32`,a),c=e.allocate(`key-saddle`,`float32`,a),l=e.allocate(`parent-peak`,`uint32`,a);return e.graph.add(new T({grid:n,elevation:r,output:{prominence:s.view,keySaddle:c.view,parentPeak:l.view}})),{outputs:{terrainContext:_(e,t.detail),prominence:s,keySaddle:c,parentPeak:l,centers:o},update:e=>{let n=y(t,t.noise,e.noise);for(let t=0;t<n.length;t++)n[t]*=e.relief;i.write(n)}}},interaction:{kind:`probe`,hint:`hover a peak`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=i(n.prominence),o=i(n.keySaddle),s=i(n.parentPeak);if(!a||!o||!s)return{readout:`prominence of each peak`};let c=-1,l=1/0;for(let n=0;n<a.length;n++){if(!(a[n]>0))continue;let[i,o]=g(t,r,n%t.columns,Math.floor(n/t.columns)),s=Math.hypot(i-e.x,o-e.y);s<l&&(l=s,c=n)}if(c<0)return{readout:`no peaks`};let u=g(t,r,c%t.columns,Math.floor(c/t.columns)),d=s[c],f=[{shape:`crosshair`,at:u}];return d!==c&&d<a.length&&f.push({shape:`line`,from:u,to:g(t,r,d%t.columns,Math.floor(d/t.columns)),dashed:!0}),{glyphs:f,readout:`prominence ${Math.round(a[c])} m · key saddle ${Math.round(o[c])} m`}}},draw:({outputs:e,inputs:t,values:n})=>[e.terrainContext,{layer:`dots`,positions:e.centers,values:n.output===0?e.prominence:e.keySaddle,fade:!0,sizeByValue:!0,range:n.output===0?[0,60]:[650,2300],radius:10}]});export{E as default};