import{d as e,h as t,n}from"./construction-snapshot-DoJVhTks.js";import{n as r,t as i}from"./network-topology-D81-sX4w.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,D as s,N as c,_ as l,j as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as m}from"./define-run-CmSjKmXo.js";import{m as h}from"./inputs-whB07slW.js";import{M as g}from"./pointer-overlay-BrluZLp7.js";import{d as _,i as v,n as y,p as b,v as x}from"./roads-B18-dw0U.js";import{u as S}from"./display-Bh6QGL9b.js";import{xd as C}from"./entry-preview-BpX85BBF.js";var w=65536,T=1e7,E=[`vertices`,`edges`,`lengths`,`costs`,`counts`,`complete`];function D(e){let t=n(e,[`id`,`topology`,`sources`,`targets`,`routeCount`,`maximumExpansions`,`maximumFrontierSize`,`output`]);return Object.freeze({...t,topology:t.topology&&n(t.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:n(t.output,E)})}var O=class{id;props;nodeCount;maximumExpansions;maximumFrontierSize;constructor(e){let t=D(e);this.props=t,this.id=t.id??`alternative-routes`,this.nodeCount=r(this.id,t.topology,{weights:!0}).nodeCount,l(this.id,`nodeCount`,this.nodeCount,1,256),l(this.id,`routeCount`,t.routeCount,1,32),this.maximumFrontierSize=t.maximumFrontierSize??1024,l(this.id,`maximumFrontierSize`,this.maximumFrontierSize,1,w),this.maximumExpansions=t.maximumExpansions??1e5,l(this.id,`maximumExpansions`,this.maximumExpansions,1,T);for(let[e,n]of[[`sources`,t.sources],[`targets`,t.targets]])u(n,[`uint32`],`${this.id} ${e}`);l(this.id,`sources rows`,t.sources.length,0),c(this.id,`targets`,t.targets,t.sources.length);let n=t.sources.length*t.routeCount;for(let[e,r]of Object.entries({"output path rows":n*this.nodeCount,metadataWords:t.sources.length*(4+t.routeCount*2),frontierWords:t.sources.length*this.maximumFrontierSize*(2+2*this.nodeCount)}))l(this.id,e,r,0);for(let e of E){let r=t.output[e];u(r,[e===`costs`?`float32`:`uint32`],`${this.id} output.${e}`);let i=e===`vertices`||e===`edges`?n*this.nodeCount:e===`counts`||e===`complete`?t.sources.length:n;c(this.id,`output.${e}`,r,i)}p(this.id,t.output),d(this.id,Object.values(t.output),[...i(t.topology),t.sources,t.targets])}getCommandNodes(n){if(this.props.sources.length===0)return[];let{id:r,props:c,nodeCount:l}=this;s(r,n,[...i(c.topology),c.sources,c.targets,...Object.values(c.output)]);let u=c.sources.length*this.maximumFrontierSize*(2+2*l);f(n,r,Object.fromEntries([...i(c.topology),c.sources,c.targets,...Object.values(c.output)].map((e,t)=>[`view ${t}`,e])));for(let[e,a]of Object.entries({metadata:c.sources.length*(4+c.routeCount*2)*4,frontier:u*4,...Object.fromEntries([...i(c.topology),c.sources,c.targets,...Object.values(c.output)].filter(e=>e!==void 0).map((e,n)=>[`view ${n}`,t(e).size]))}))o(n.device,r,e,a,`reduce query count or maximumFrontierSize`);let d=e(n,`${r}-metadata`,`uint32`,c.sources.length*(4+c.routeCount*2)),p=e(n,`${r}-frontier`,`uint32`,u),m=4+c.routeCount*2,h=`const NODE_COUNT: u32 = ${l}u; const EDGE_COUNT: u32 = ${c.topology.neighbors.length}u; const ROUTE_COUNT: u32 = ${c.routeCount}u; const STRIDE: u32 = ${m}u; const NONE: u32 = 0xffffffffu;`;return[a(n,{id:`${r}-queries`,operation:`GPUAlternativeRoutes`,variant:`queries`,invocationCount:c.sources.length,bindings:[{name:`sources`,view:c.sources,type:`u32`,access:`read`},{name:`targets`,view:c.targets,type:`u32`,access:`read`},{name:`metadata`,view:d,type:`u32`,access:`read_write`}],declarations:h,body:`metadata[metadataOffset + index * STRIDE] = sources[sourcesOffset + index]; metadata[metadataOffset + index * STRIDE + 1u] = targets[targetsOffset + index];`}),a(n,{id:`${r}-search`,operation:`GPUAlternativeRoutes`,variant:`search`,invocationCount:c.sources.length,bindings:[{name:`offsets`,view:c.topology.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:c.topology.neighbors,type:`u32`,access:`read`},{name:`weights`,view:c.topology.weights,type:`f32`,access:`read`},{name:`metadata`,view:d,type:`u32`,access:`read_write`},{name:`vertices`,view:c.output.vertices,type:`u32`,access:`read_write`},{name:`edges`,view:c.output.edges,type:`u32`,access:`read_write`},{name:`frontier`,view:p,type:`u32`,access:`read_write`}],declarations:h+`
const RECORD_SIZE: u32 = ${2+2*l}u;
const FRONTIER_SIZE: u32 = ${this.maximumFrontierSize}u;
fn precedes(first: u32, second: u32) -> bool {
  let firstCost = bitcast<f32>(frontier[first]);
  let secondCost = bitcast<f32>(frontier[second]);
  if (firstCost != secondCost) { return firstCost < secondCost; }
  let firstLength = frontier[first + 1u]; let secondLength = frontier[second + 1u];
  for (var slot = 0u; slot + 1u < min(firstLength, secondLength); slot++) {
    let firstEdge = frontier[first + 2u + NODE_COUNT + slot];
    let secondEdge = frontier[second + 2u + NODE_COUNT + slot];
    if (firstEdge != secondEdge) { return firstEdge < secondEdge; }
  }
  return firstLength < secondLength;
}
fn swapRecords(first: u32, second: u32) {
  for (var slot = 0u; slot < RECORD_SIZE; slot++) {
    let temporary = frontier[first + slot];
    frontier[first + slot] = frontier[second + slot]; frontier[second + slot] = temporary;
  }
}`,body:`let base = metadataOffset + index * STRIDE;
  let source = metadata[base]; let destination = metadata[base + 1u];
  let pathBase = index * ROUTE_COUNT * NODE_COUNT;
  for (var slot = 0u; slot < ROUTE_COUNT * NODE_COUNT; slot++) { vertices[verticesOffset + pathBase + slot] = NONE; edges[edgesOffset + pathBase + slot] = NONE; }
  for (var route = 0u; route < ROUTE_COUNT; route++) { metadata[base + 4u + route * 2u] = 0u; metadata[base + 5u + route * 2u] = 0x7f800000u; }
  metadata[base + 2u] = 0u; metadata[base + 3u] = 1u;
  if (source >= NODE_COUNT || destination >= NODE_COUNT) { return; }
  var path: array<u32, ${l}>; var pathEdges: array<u32, ${l}>;
  let frontierBase = frontierOffset + index * FRONTIER_SIZE * RECORD_SIZE;
  frontier[frontierBase] = 0u; frontier[frontierBase + 1u] = 1u;
  frontier[frontierBase + 2u] = source;
  var pending = 1u; var count = 0u; var expansions = 0u; var stopped = false;
  loop {
    if (pending == 0u || count == ROUTE_COUNT || stopped) { break; }
    let cost = bitcast<f32>(frontier[frontierBase]);
    let length = frontier[frontierBase + 1u];
    for (var slot = 0u; slot < length; slot++) {
      path[slot] = frontier[frontierBase + 2u + slot];
      if (slot + 1u < length) { pathEdges[slot] = frontier[frontierBase + 2u + NODE_COUNT + slot]; }
    }
    pending--;
    if (pending > 0u) {
      swapRecords(frontierBase, frontierBase + pending * RECORD_SIZE);
      var parent = 0u;
      loop {
        var child = parent * 2u + 1u;
        if (child >= pending) { break; }
        if (child + 1u < pending && precedes(frontierBase + (child + 1u) * RECORD_SIZE, frontierBase + child * RECORD_SIZE)) { child++; }
        if (!precedes(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE)) { break; }
        swapRecords(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE); parent = child;
      }
    }
    let vertex = path[length - 1u];
    if (vertex == destination) {
      metadata[base + 4u + count * 2u] = length;
      metadata[base + 5u + count * 2u] = bitcast<u32>(cost);
      for (var slot = 0u; slot < length; slot++) {
        vertices[verticesOffset + pathBase + count * NODE_COUNT + slot] = path[slot];
        if (slot + 1u < length) { edges[edgesOffset + pathBase + count * NODE_COUNT + slot] = pathEdges[slot]; }
      }
      count++; continue;
    }
    for (var edge = min(offsets[offsetsOffset + vertex], EDGE_COUNT); edge < min(offsets[offsetsOffset + vertex + 1u], EDGE_COUNT); edge++) {
      if (expansions >= ${this.maximumExpansions}u) { stopped = true; break; }
      expansions++;
      let neighbor = neighbors[neighborsOffset + edge]; let weight = weights[weightsOffset + edge];
      if (neighbor >= NODE_COUNT || !(weight >= 0.0) || (bitcast<u32>(weight) & 0x7f800000u) == 0x7f800000u) { continue; }
      var repeated = false;
      for (var slot = 0u; slot < length; slot++) { if (path[slot] == neighbor) { repeated = true; break; } }
      if (repeated || length == NODE_COUNT) { continue; }
      let nextCost = cost + weight;
      if ((bitcast<u32>(nextCost) & 0x7f800000u) == 0x7f800000u) { continue; }
      if (pending == FRONTIER_SIZE) { stopped = true; break; }
      let record = frontierBase + pending * RECORD_SIZE;
      frontier[record] = bitcast<u32>(nextCost); frontier[record + 1u] = length + 1u;
      for (var slot = 0u; slot < length; slot++) {
        frontier[record + 2u + slot] = path[slot];
        if (slot + 1u < length) { frontier[record + 2u + NODE_COUNT + slot] = pathEdges[slot]; }
      }
      frontier[record + 2u + length] = neighbor;
      frontier[record + 2u + NODE_COUNT + length - 1u] = edge;
      var child = pending; pending++;
      loop {
        if (child == 0u) { break; }
        let parent = (child - 1u) / 2u;
        if (!precedes(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE)) { break; }
        swapRecords(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE); child = parent;
      }
    }
  }
  if (stopped) { metadata[base + 3u] = 0u; }
  metadata[base + 2u] = count;`}),a(n,{id:`${r}-publish`,operation:`GPUAlternativeRoutes`,variant:`publish`,invocationCount:c.sources.length,bindings:[{name:`metadata`,view:d,type:`u32`,access:`read`},{name:`lengths`,view:c.output.lengths,type:`u32`,access:`read_write`},{name:`costs`,view:c.output.costs,type:`f32`,access:`read_write`},{name:`counts`,view:c.output.counts,type:`u32`,access:`read_write`},{name:`complete`,view:c.output.complete,type:`u32`,access:`read_write`}],declarations:h,body:`let base = metadataOffset + index * STRIDE;
  counts[countsOffset + index] = metadata[base + 2u]; complete[completeOffset + index] = metadata[base + 3u];
  for (var route = 0u; route < ROUTE_COUNT; route++) {
    lengths[lengthsOffset + index * ROUTE_COUNT + route] = metadata[base + 4u + route * 2u];
    costs[costsOffset + index * ROUTE_COUNT + route] = bitcast<f32>(metadata[base + 5u + route * 2u]);
  }`})]}},k=[[1,.78,.25,1],[.35,.8,1,1],[1,.4,.6,1],[.6,1,.5,1]],A=m({parameters:C,caption:`The k cheapest simple routes between two intersections, one color per route.`,createInputs:({random:e,world:t})=>{let n=v(e,t,7),r=n.findNearestNode(t.width*.7,.75);return{network:n,source:n.findNearestNode(t.width*.3,.25),defaultTarget:r,target:r,index:y(n),costs:new Float32Array(n.slotCount)}},build(e,t,n){let{network:r}=t,i=Math.round(n.routeCount),{topology:a,weights:o}=h(e,r),s=e.allocate(`vertices`,`uint32`,i*r.nodeCount),c=e.allocate(`edges`,`uint32`,i*r.nodeCount),l=e.allocate(`lengths`,`uint32`,i),u=e.allocate(`costs`,`float32`,i),d=e.allocate(`counts`,`uint32`,1),f=e.allocate(`complete`,`uint32`,1),p=e.allocate(`targets`,`uint32`,1),m=e.allocate(`target-position`,`float32x2`,1);e.graph.add(new O({topology:a,sources:e.upload(`sources`,`uint32`,Uint32Array.of(t.source)).view,targets:p.view,routeCount:i,maximumExpansions:1e6,maximumFrontierSize:8192,output:{vertices:s.view,edges:c.view,lengths:l.view,costs:u.view,counts:d.view,complete:f.view}}));let g=e.upload(`node-positions`,`float32`,r.nodes),_=Array.from({length:i},(t,n)=>S(e,{id:`route-${n}`,vertices:s,nodePositions:g,routeIndex:n,stride:r.nodeCount}));return{outputs:{...x(e,r),routes:_,costs:u,counts:d,complete:f,source:e.upload(`source-position`,`float32x2`,Float32Array.of(r.nodes[t.source*2],r.nodes[t.source*2+1])),target:m},update:e=>{p.write(Uint32Array.of(t.target)),m.write(Float32Array.of(r.nodes[t.target*2],r.nodes[t.target*2+1])),r.fillWeights(t.costs,e.congestion),o.write(t.costs)}}},rebuildOn:[`routeCount`],interaction:{kind:`place`,hint:`place the target`,rest:({inputs:e,toUnit:t})=>t([e.network.nodes[e.defaultTarget*2],e.network.nodes[e.defaultTarget*2+1]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=g(t.index,e.x,e.y,t.target),o=a!==t.target;t.target=a;let s=i(n.costs),c=i(n.counts)?.[0],l=i(n.complete)?.[0],u=Math.round(r.routeCount),d=`routes pending / ${u}`;if(!o&&s&&c!==void 0&&l!==void 0){let e=Array.from(s.subarray(0,c),e=>Number.isFinite(e)&&e<0x56bc75e2d63100000?e.toFixed(2):`-`).join(` / `);d=`routes ${c} / ${u}`,e&&(d+=` · costs ${e}`),l===0&&(d+=` · incomplete search`)}return{rerun:o,glyphs:[{shape:`crosshair`,at:[t.network.nodes[a*2],t.network.nodes[a*2+1]],size:14}],readout:d}}},draw:({inputs:e,outputs:t,theme:n})=>[b(t),...t.routes.map((t,n)=>({layer:`lines`,segments:t,count:e.network.nodeCount-1,radius:4.6-n*.9,color:k[n]})).reverse(),..._(t.source,n,{colorIndex:4}),..._(t.target,n,{colorIndex:2})]});export{A as default};