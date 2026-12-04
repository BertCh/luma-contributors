import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./validate-writable-import-handles-G4nkyxoD.js";import{n,r}from"./construction-snapshot-DoJVhTks.js";import{N as i,O as a,P as o,_ as s,j as c,o as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as m,d as h,s as g,v as _}from"./wgsl-kernel-nodes-fscJqtt3.js";var v=`dirty-region-invalidation`,y=`GPUDirtyRegionInvalidation`,b=l(4);function x(t,n=0){e(v,Array.isArray(t)&&t.length===4,`pixelBounds must contain four half-open edges`);let[r,i,a,o]=t;for(let[e,t]of Object.entries({minimumColumn:r,minimumRow:i,maximumColumn:a,maximumRow:o}))s(v,`pixelBounds.${e}`,t,0);return e(v,r<=a&&i<=o,`pixelBounds must have ordered half-open edges`),s(v,`firstStage`,n,0,63),new Uint32Array([r,i,a,o,n])}var S=`
const DIRTY_TILE_SIZE: u32 = 8u;

// Convert the exact half-open pixel rectangle to a half-open rectangle of intersecting tiles.
fn getDirtyTileBounds(pixelBounds: vec4<u32>) -> vec4<u32> {
  if (any(pixelBounds.xy >= pixelBounds.zw)) {
    return vec4<u32>(0u);
  }
  let firstTile = pixelBounds.xy / vec2<u32>(DIRTY_TILE_SIZE);
  let lastTile = (pixelBounds.zw - vec2<u32>(1u)) / vec2<u32>(DIRTY_TILE_SIZE);
  return vec4<u32>(firstTile, lastTile + vec2<u32>(1u));
}
`,C=`
fn loadDirtyBounds() -> vec4<u32> {
  return vec4<u32>(dirtyBounds[dirtyBoundsOffset], dirtyBounds[dirtyBoundsOffset + 1u],
    dirtyBounds[dirtyBoundsOffset + 2u], dirtyBounds[dirtyBoundsOffset + 3u]);
}
`,w=[`RASTER_WIDTH`,`RASTER_HEIGHT`,`DIRTY_TILE_SIZE`,`getDirtyTileBounds`,`loadDirtyBounds`,`recomputeDirtyCell`],T=new Set([`any`,`array`,`f32`,`i32`,`u32`,`vec2`,`vec4`]);function E(e,t){let{id:n,width:r,height:i,tileColumnCount:a,tileCount:o,stageIndex:s,stageCount:c,stage:l,parameters:u,previousBounds:d,output:f,status:p}=t,_={RASTER_WIDTH:r,RASTER_HEIGHT:i},v=`override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;`,b=g(e,{id:`${n}-bounds`,operation:y,variant:`dilate-dirty-bounds`,invocationCount:1,bindings:[h(`parameters`,u),...d?[h(`previousBounds`,d)]:[],h(`dirtyBounds`,f.pixelBounds,`read_write`),h(`dirtyTileCount`,f.status.count,`read_write`),...s===0?[h(`complete`,p.complete,`read_write`),h(`invalidCount`,p.invalidCount,`read_write`)]:[]],declarations:`${S}
${v}
override STAGE_INDEX: u32;
override STAGE_COUNT: u32;
override INFLUENCE_RADIUS: u32;`,constants:{..._,STAGE_INDEX:s,STAGE_COUNT:c,INFLUENCE_RADIUS:l.radius},body:`
  let firstStage = parameters[parametersOffset + 4u];
  let seed = vec4<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let validEdit = firstStage < STAGE_COUNT && all(seed.xy <= seed.zw);
  ${s===0?`complete[completeOffset] = select(0u, 1u, validEdit);
  invalidCount[invalidCountOffset] = select(1u, 0u, validEdit);`:``}

  var resultBounds = vec4<u32>(0u);
  if (validEdit && STAGE_INDEX >= firstStage) {
    let rasterExtent = vec2<u32>(RASTER_WIDTH, RASTER_HEIGHT);
    var sourceBounds = vec4<u32>(min(seed.xy, rasterExtent), min(seed.zw, rasterExtent));
    ${d?`if (STAGE_INDEX > firstStage) {
      sourceBounds = vec4<u32>(previousBounds[previousBoundsOffset],
        previousBounds[previousBoundsOffset + 1u], previousBounds[previousBoundsOffset + 2u],
        previousBounds[previousBoundsOffset + 3u]);
    }`:``}
    // Empty input stays empty. Unsigned subtraction saturates at the raster origin.
    if (all(sourceBounds.xy < sourceBounds.zw)) {
      let radius = vec2<u32>(INFLUENCE_RADIUS);
      let minimum = sourceBounds.xy - min(sourceBounds.xy, radius);
      let maximum = min(sourceBounds.zw + radius, rasterExtent);
      resultBounds = vec4<u32>(minimum, maximum);
    }
  }
  dirtyBounds[dirtyBoundsOffset] = resultBounds.x;
  dirtyBounds[dirtyBoundsOffset + 1u] = resultBounds.y;
  dirtyBounds[dirtyBoundsOffset + 2u] = resultBounds.z;
  dirtyBounds[dirtyBoundsOffset + 3u] = resultBounds.w;
  let tileBounds = getDirtyTileBounds(resultBounds);
  let tileExtent = tileBounds.zw - tileBounds.xy;
  dirtyTileCount[dirtyTileCountOffset] = tileExtent.x * tileExtent.y;`}),x=g(e,{id:`${n}-mask`,operation:y,variant:`publish-dirty-tile-mask`,invocationCount:o,bindings:[h(`dirtyBounds`,f.pixelBounds),h(`tileMask`,f.tileMask,`read_write`)],declarations:`${S}
${C}
override TILE_COLUMN_COUNT: u32;`,constants:{TILE_COLUMN_COUNT:a},body:`
  let tileBounds = getDirtyTileBounds(loadDirtyBounds());
  let tile = vec2<u32>(index % TILE_COLUMN_COUNT, index / TILE_COLUMN_COUNT);
  tileMask[tileMaskOffset + index] = select(0u, 1u,
    all(tile >= tileBounds.xy) && all(tile < tileBounds.zw));`}),w=m(e,{id:`${n}-dispatch`,operation:y,count:f.status.count,maximumItemCount:o,workgroupSize:64,invocationsPerItem:64}),T=g(e,{id:`${n}-recompute`,operation:y,variant:`recompute-dirty-raster-tiles`,invocationCount:o*64,workgroupSize:64,condition:w.condition,extraResources:[{buffer:w.condition.buffer,usage:`indirect`}],bindings:[h(`dirtyBounds`,f.pixelBounds),...l.bindings.map(({name:e,view:t,access:n})=>h(e,t,n))],declarations:`${S}
${C}
${v}
${l.source}`,constants:_,body:`
  let tileBounds = getDirtyTileBounds(loadDirtyBounds());
  let tileExtent = tileBounds.zw - tileBounds.xy;
  // A folded indirect dispatch can pad its last dispatch row. Guard before division/indexing.
  if (workgroupIndex >= tileExtent.x * tileExtent.y) { return; }
  let tile = tileBounds.xy + vec2<u32>(workgroupIndex % tileExtent.x,
    workgroupIndex / tileExtent.x);
  let cell = tile * vec2<u32>(DIRTY_TILE_SIZE) +
    vec2<u32>(localInvocationIndex % DIRTY_TILE_SIZE, localInvocationIndex / DIRTY_TILE_SIZE);
  if (cell.x >= RASTER_WIDTH || cell.y >= RASTER_HEIGHT) { return; }
  recomputeDirtyCell(cell.x, cell.y, cell.y * RASTER_WIDTH + cell.x);`});return[b,x,w.updateNode,T]}var D=4,O=[`complete`,`invalidCount`],k=[`count`],A=[`float32`,`uint32`,`sint32`];function j(e,t,n,r){c(n,[`uint32`],`${e} ${t}`,e),i(e,t,n,r)}function M(t,n){let r=new Map;for(let i=n.length-1;i>=0;i--){let{bindings:a}=n[i];for(let[n,{access:o,view:s}]of a.entries()){if(o!==`read`)continue;let a=s.byteOffset+s.length*s.rowByteLength,c=r.get(s.buffer)?.find(e=>e.begin<a&&s.byteOffset<e.end);e(t,c===void 0,`stages[${i}].bindings[${n}].view must not overlap a cache written by later ${c?.path}`)}for(let[e,{access:t,view:n}]of a.entries()){if(t!==`read_write`)continue;let a=r.get(n.buffer)??[];a.push({path:`stages[${i}].bindings[${e}].view`,begin:n.byteOffset,end:n.byteOffset+n.length*n.rowByteLength}),r.set(n.buffer,a)}}}var N=class{id;estimatedCommandNodeCount;props;boundViews;tileColumnCount;tileCount;constructor(l){let f=n(l,[`id`,`width`,`height`,`parameters`]);this.id=f.id??`dirty-region-invalidation`;let{id:m}=this,{width:h,height:g,parameters:v}=f;s(m,`width`,h,1,b),s(m,`height`,g,1,b);let y=h*g;a(m,`width * height cells`,y,b),this.tileColumnCount=Math.ceil(h/8),this.tileCount=this.tileColumnCount*Math.ceil(g/8);let x=l.stages,S=l.output;e(m,!!Array.isArray(x),`stages must be an ordered array`),s(m,`stages.length`,x.length,1,64);let C=x.slice();e(m,!!S,`output must supply the stage outputs and status`);let E=n(S,[`stages`,`status`]);e(m,!!Array.isArray(E.stages),`output.stages must be an ordered array`),e(m,E.stages.length===C.length,`output.stages.length must equal stages.length (${C.length})`);let N=E.stages.slice();j(m,`parameters`,v,5),e(m,!!E.status,`output.status must supply complete and invalidCount`);let P=r(m,E.status,O);j(m,`output.status.complete`,P.complete,1),j(m,`output.status.invalidCount`,P.invalidCount,1);let F={"output.status.complete":P.complete,"output.status.invalidCount":P.invalidCount},I={...F},L={},R={},z=Array.from(C,(t,r)=>{let a=`stages[${r}]`;e(m,!!t,`${a} must supply a raster stage`);let l=n(t,[`radius`,`source`,`bindings`]);s(m,`${a}.radius`,l.radius,0,Math.max(h,g)),e(m,typeof l.source==`string`&&l.source.trim().length>0,`${a}.source must supply WGSL for recomputeDirtyCell`),e(m,!!Array.isArray(l.bindings),`${a}.bindings must be an array`),s(m,`${a}.bindings.length`,l.bindings.length,1,7);let u={},d={},f=Array.from(l.bindings.slice(),(t,r)=>{let o=`${a}.bindings[${r}]`;e(m,!!t,`${o} must supply a raster binding`);let l=n(t,[`name`,`view`,`kind`,`access`]);return e(m,l.access===`read`||l.access===`read_write`,`${o}.access must be read or read_write`),e(m,l.kind===`raster`||l.kind===`auxiliary`&&l.access===`read`,`${o}.kind must be raster or a read-only auxiliary`),e(m,!T.has(l.name),`${o}.name must not shadow a generated WGSL builtin (${l.name})`),c(l.view,A,`${m} ${o}.view`,m),l.kind===`raster`?i(m,`${o}.view`,l.view,y):s(m,`${o}.view.length`,l.view.length,1),L[o]=l.view,l.access===`read_write`?(e(m,!l.view.buffer.transient,`${o}.view must use an imported persistent raster cache`),d[o]=l.view,R[o]=l.view):u[o]=l.view,l});return e(m,Object.keys(d).length>0,`${a}.bindings must have at least one read_write raster cache`),_(`${m} ${a}.bindings`,[{name:`dirtyBounds`},...f],[],[`main`,`INVOCATION_COUNT`,`WGSL_KERNEL_DISPATCH_X`,`WGSL_KERNEL_DISPATCH_Y`,...w]),o(m,d,u),p(m,d,{strictAlignedBindings:!0}),Object.freeze({...l,bindings:Object.freeze(f)})}),B=Array.from(N,(t,i)=>{let a=`output.stages[${i}]`;e(m,!!t,`${a} must supply a stage output`);let o=n(t,[`pixelBounds`,`tileMask`,`status`]);e(m,!!o.status,`${a}.status must supply count`);let s=r(m,o.status,k,`${a}.status`);return j(m,`${a}.pixelBounds`,o.pixelBounds,4),j(m,`${a}.tileMask`,o.tileMask,this.tileCount),j(m,`${a}.status.count`,s.count,1),I[`${a}.pixelBounds`]=o.pixelBounds,I[`${a}.tileMask`]=o.tileMask,I[`${a}.status.count`]=s.count,Object.freeze({...o,status:s})});for(let[e,t]of B.entries()){let n=`output.stages[${e}]`,r=B[e-1]?.pixelBounds,i={[`${n}.pixelBounds`]:t.pixelBounds},a={...i,[`${n}.status.count`]:t.status.count,...e===0?F:{}};p(m,a,{strictAlignedBindings:!0}),o(m,a,{[`output.stages[${e-1}].pixelBounds`]:r}),o(m,{[`${n}.tileMask`]:t.tileMask},i)}d(m,I,{parameters:v,...L}),d(m,R,{parameters:v});let V={...I,...R};p(m,V,{separateDispatches:!0}),t(m,V,{parameters:v,...L}),M(m,z),this.boundViews=Object.freeze({parameters:v,...I,...L}),this.estimatedCommandNodeCount=D*z.length,u(m,this.estimatedCommandNodeCount),this.props=Object.freeze({...f,stages:Object.freeze(z),output:Object.freeze({status:P,stages:Object.freeze(B)})})}getCommandNodes(e){let{id:t,props:n,tileColumnCount:r,tileCount:i}=this;f(e,t,this.boundViews);let o=e.device.limits;a(t,`tile workgroup size`,64,Math.min(o.maxComputeWorkgroupSizeX,o.maxComputeInvocationsPerWorkgroup));for(let[e,r]of n.stages.entries())a(t,`stages[${e}].bindings.length with dirty bounds`,r.bindings.length+1,o.maxStorageBuffersPerShaderStage);return n.stages.flatMap((a,o)=>E(e,{id:`${t}-stage-${o}`,width:n.width,height:n.height,tileColumnCount:r,tileCount:i,stageIndex:o,stageCount:n.stages.length,stage:a,parameters:n.parameters,previousBounds:n.output.stages[o-1]?.pixelBounds,output:n.output.stages[o],status:n.output.status}))}};export{x as n,N as t};