import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{C as n,_ as r,v as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{a,n as o,o as s,r as c,s as l}from"./fitting-utils-gmvZEPcI.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as d,t as f}from"./graph-chunk-groups-Dy8Uitqd.js";var p=[`id`,`rowCount`,`parameterCount`,`gradients`,`mask`,`output`],m=[`sums`],h=class{id;props;estimatedCommandNodeCount;constructor(e){let n=Object.freeze({...t(e,p),output:t(e.output,m)});this.id=n.id??`fitting-gradient-sums`,this.props=n,r(this.id,`rowCount`,n.rowCount,0,c),r(this.id,`parameterCount`,n.parameterCount,1,o),s(this.id,`gradients`,n.gradients,`float32`,n.rowCount*n.parameterCount),s(this.id,`output.sums`,n.output.sums,`float32`,n.parameterCount),n.mask&&s(this.id,`mask`,n.mask,`uint32`,n.rowCount),l(this.id,[n.output.sums],[n.gradients,...n.mask?[n.mask]:[]]);let a=Math.max(1,Math.ceil(n.rowCount/256));this.estimatedCommandNodeCount=1+Math.ceil(Math.log2(a)),i(this.id,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:i,props:o}=this,{rowCount:s,parameterCount:c,gradients:l,mask:p,output:m}=o,h=Math.max(1,Math.ceil(s/256));a(i,t,[l,m.sums,...p?[p]:[]]),n(t.device,i,`gradient partials`,h*c*4,`reduce the minibatch or parameter count`),r(i,`gradient partials byteLength`,h*c*Float32Array.BYTES_PER_ELEMENT,0,t.device.limits.maxBufferSize),h>1&&d(t,i,2);let g=h===1?m.sums:e(t,`${i}-tiles`,`float32`,h*c),_=[u(t,{id:`${i}-tiles`,operation:`GPUFittingGradientSums`,variant:`row-tiles`,invocationCount:h*c,bindings:[{name:`gradients`,view:l,type:`f32`,access:`read`},...p?[{name:`mask`,view:p,type:`u32`,access:`read`}]:[],{name:`partials`,view:g,type:`f32`,access:`read_write`}],body:`let parameter = index % ${c}u;
  let firstRow = (index / ${c}u) * 256u;
  var total = 0.0;
  for (var offset = 0u; offset < 256u; offset++) {
    let row = firstRow + offset;
    if (row < ${s}u) {
      ${p?`if (mask[maskOffset + row] == 0u) { continue; }`:``}
      total += gradients[gradientsOffset + row * ${c}u + parameter];
    }
  }
  partials[partialsOffset + index] = total;`})],v=0;for(;h>1;){let n=Math.ceil(h/2),r=n===1?m.sums:e(t,`${i}-level-${v}`,`float32`,n*c);_.push(f(t,{id:`${i}-merge-${v++}`,operation:`GPUFittingGradientSums`,variant:`pairwise-merge`,invocationCount:n*c,bindings:[{name:`source`,view:g,type:`f32`,access:`read`},{name:`destination`,view:r,type:`f32`,access:`read_write`}],body:`let parameter = index % ${c}u;
  let firstTile = 2u * (index / ${c}u);
  var total = source[sourceOffset + firstTile * ${c}u + parameter];
  let sourceTileCount = (arrayLength(&source) - sourceOffset) / ${c}u;
  if (firstTile + 1u < sourceTileCount) {
    total += source[sourceOffset + (firstTile + 1u) * ${c}u + parameter];
  }
  destination[destinationOffset + index] = total;`})),g=r,h=n}return _}};export{h as t};