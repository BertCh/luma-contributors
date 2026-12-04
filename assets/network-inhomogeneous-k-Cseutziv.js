import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./scaled-quotient-wgsl-UDyhQag6.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{o as i,s as a}from"./network-view-utils-Byx8CXxa.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{O as s,_ as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u}from"./wgsl-common-BKrfDSni.js";import{n as d}from"./point-process-utils-BGEM_7jZ.js";import{n as f}from"./define-run-CmSjKmXo.js";import{l as p,n as m}from"./access-D1nF2LEq.js";import{i as h,p as g,t as _,u as v}from"./roads-B18-dw0U.js";import{R as y,z as b}from"./pointer-overlay-BrluZLp7.js";import{Wu as x}from"./entry-preview-BpX85BBF.js";var S=1024,C=1048576,w=65536,T=16777216,E=65536,D=256,O=256,k=256,A=`1.0e-5`,j=[`none`,`ang`],M=[`network-length`,`inverse-intensity`,`inverse-intensity-squared`],N=class{id;props;constructor(t){let n=F(t);this.id=n.id??`network-inhomogeneous-k`,this.props=n,a(this.id,n.output,[{outputs:{k:n.output.k,numerator:n.output.numerator,status:n.output.status},inputs:{normalization:n.output.normalization}}]);let r=n.eventNodeIds.length,i=r*r,o=n.maximumPairCount??1048576,{id:u}=this;c(u,`maximumPairCount`,o,1,C),s(u,`event pairs (eventNodeIds rows squared)`,i,o),c(u,`eventNodeIds rows`,r,1,S),c(u,`nodeCount`,n.nodeCount,1,w),s(u,`nodeDistances rows (eventNodeIds rows times nodeCount)`,r*n.nodeCount,T),c(u,`edgeLengths rows`,n.edgeLengths.length,1,E),c(u,`radii rows`,n.radii.length,1,D),e(u,n.correction===void 0||j.includes(n.correction),`correction must be one of ${j.join(`, `)}`),e(u,n.normalization===void 0||M.includes(n.normalization),`normalization must be one of ${M.join(`, `)}`),d(u,`eventNodeIds`,n.eventNodeIds,[`uint32`],r),d(u,`intensity`,n.intensity,[`float32`],r),d(u,`nodeDistances`,n.nodeDistances,[`float32`],r*n.nodeCount),d(u,`edgeLengths`,n.edgeLengths,[`float32`],n.edgeLengths.length),d(u,`edgeNodes`,n.edgeNodes,[`uint32x2`],n.edgeLengths.length),e(u,n.edgeNodes.length===n.edgeLengths.length,`edgeNodes must hold one row per edge length`),d(u,`radii`,n.radii,[`float32`],n.radii.length),d(u,`output.k`,n.output.k,[`float32`],n.radii.length),d(u,`output.numerator`,n.output.numerator,[`float32`],n.radii.length),d(u,`output.normalization`,n.output.normalization,[`float32`],3),d(u,`output.status`,n.output.status,[`uint32`],n.radii.length),l(this.id,Object.values(n.output),P(n))}getCommandNodes(e){let{id:r,props:a}=this,s=a.eventNodeIds.length,c=s*s,l=s*a.nodeCount,d=a.correction??`ang`,f=a.normalization??`network-length`;i(r,e,[...P(a),...Object.values(a.output)]),i(r,e,[],{pairs:c*8,pairStatus:c*4});let p=n(e,`${r}-pairs`,`float32x2`,c),m=n(e,`${r}-pair-status`,`uint32`,c),h=n(e,`${r}-input-status`,`uint32`,1),g=`${u}
${t}
fn nodeDistance(event: u32, node: u32) -> f32 {
  return distances[distancesOffset + event * ${a.nodeCount}u + node];
}
const NO_MERGED_NODE: u32 = 0xffffffffu;
// Two nodes that are both within the tolerance of the shell and joined by an edge that is tight
// within the tolerance (a shortest-path edge, so at most about two tolerances long) hold one
// level-set location between them, not two. The later of the two (larger distance, then larger
// node ID) is merged into the earlier; this returns the merged node of an edge, or NO_MERGED_NODE.
// The earliest node of such a run is never merged, so every run keeps exactly its entries.
fn getShellMergedNode(event: u32, edge: u32, pairDistance: f32, shellTolerance: f32) -> u32 {
  let first = edges[edgesOffset + 2u * edge];
  let second = edges[edgesOffset + 2u * edge + 1u];
  if (first >= ${a.nodeCount}u || second >= ${a.nodeCount}u || first == second) { return NO_MERGED_NODE; }
  let firstDistance = nodeDistance(event, first);
  let secondDistance = nodeDistance(event, second);
  if (!isFiniteFloat(firstDistance) || !isFiniteFloat(secondDistance)) { return NO_MERGED_NODE; }
  if (abs(firstDistance - pairDistance) > shellTolerance || abs(secondDistance - pairDistance) > shellTolerance) { return NO_MERGED_NODE; }
  let length = lengths[lengthsOffset + edge];
  let isTight = abs(firstDistance + length - secondDistance) <= shellTolerance ||
    abs(secondDistance + length - firstDistance) <= shellTolerance;
  if (!isTight) { return NO_MERGED_NODE; }
  let firstIsEarlier = firstDistance < secondDistance || (firstDistance == secondDistance && first < second);
  return select(first, second, firstIsEarlier);
}`;return[o(e,{id:`${r}-normalize`,operation:`GPUNetworkInhomogeneousK`,variant:f,invocationCount:1,bindings:[{name:`eventNodes`,view:a.eventNodeIds,type:`u32`,access:`read`},{name:`intensity`,view:a.intensity,type:`f32`,access:`read`},{name:`edges`,view:a.edgeNodes,type:`u32`,access:`read`},{name:`lengths`,view:a.edgeLengths,type:`f32`,access:`read`},{name:`normalization`,view:a.output.normalization,type:`f32`,access:`read_write`},{name:`status`,view:h,type:`u32`,access:`read_write`}],declarations:`${u}
${t}`,body:`var flags = 0u;
  var length = 0.0;
  var inverseSum = 0.0;
  for (var edge = 0u; edge < ${a.edgeLengths.length}u; edge++) {
    let value = lengths[lengthsOffset + edge];
    let first = edges[edgesOffset + 2u * edge];
    let second = edges[edgesOffset + 2u * edge + 1u];
    if (!isFiniteFloat(value) || value <= 0.0 || first >= ${a.nodeCount}u || second >= ${a.nodeCount}u || first == second) { flags |= 2u; }
    length += value;
  }
  for (var event = 0u; event < ${s}u; event++) {
    let value = intensity[intensityOffset + event];
    if (!isFiniteFloat(value) || value <= 0.0 || eventNodes[eventNodesOffset + event] >= ${a.nodeCount}u) { flags |= 1u; }
    if (isFiniteFloat(value) && value > 0.0) { inverseSum += getScaledQuotient(1.0, value, 1.0, 0); }
  }
  var denominator = 0.0;
  if (isFiniteFloat(length) && length > 0.0 && isFiniteFloat(inverseSum)) {
    denominator = ${f===`network-length`?`length`:f===`inverse-intensity`?`inverseSum`:`inverseSum * getScaledQuotient(inverseSum, length, 1.0, 0)`};
  }
  if (!isFiniteFloat(length) || !isFiniteFloat(inverseSum) || !isFiniteFloat(denominator) || denominator <= 0.0) { flags |= 32u; }
  normalization[normalizationOffset] = length;
  normalization[normalizationOffset + 1u] = inverseSum;
  normalization[normalizationOffset + 2u] = denominator;
  status[statusOffset] = flags;`}),o(e,{id:`${r}-validate-distances`,operation:`GPUNetworkInhomogeneousK`,variant:`distance-table-validation`,invocationCount:Math.ceil(l/O),bindings:[{name:`distances`,view:a.nodeDistances,type:`u32`,access:`read`},{name:`status`,view:h,type:`atomic<u32>`,access:`read_write`}],body:`let first = index * ${O}u;
  let end = min(first + ${O}u, ${l}u);
  for (var entry = first; entry < end; entry++) {
    let bits = distances[distancesOffset + entry];
    if (bits > 0x7f800000u && bits != 0x80000000u) {
      atomicOr(&status[statusOffset], 4u);
      break;
    }
  }`}),o(e,{id:`${r}-pairs`,operation:`GPUNetworkInhomogeneousK`,variant:d,invocationCount:c,bindings:[{name:`distances`,view:a.nodeDistances,type:`f32`,access:`read`},{name:`eventNodes`,view:a.eventNodeIds,type:`u32`,access:`read`},{name:`intensity`,view:a.intensity,type:`f32`,access:`read`},{name:`edges`,view:a.edgeNodes,type:`u32`,access:`read`},{name:`lengths`,view:a.edgeLengths,type:`f32`,access:`read`},{name:`pairs`,view:p,type:`f32`,access:`read_write`},{name:`status`,view:m,type:`u32`,access:`read_write`}],declarations:g,body:`let source = index / ${s}u;
  let destination = index % ${s}u;
  let sourceNode = eventNodes[eventNodesOffset + source];
  let destinationNode = eventNodes[eventNodesOffset + destination];
  var flags = 0u;
  var pairDistance = bitcast<f32>(0x7f800000u | (index & 0u));
  var weight = 0.0;
  if (sourceNode >= ${a.nodeCount}u || destinationNode >= ${a.nodeCount}u) { flags |= 1u; }
  else {
    pairDistance = nodeDistance(source, destinationNode);
    if (source == destination && (bitcast<u32>(pairDistance) & 0x7fffffffu) != 0u) { flags |= 4u; }
    if (source != destination && isFiniteFloat(pairDistance) && pairDistance >= 0.0) {
      var shellCount = 1u;
      ${d===`ang`?`
      shellCount = 0u;
      // Two level-set locations closer than this along the network are one location. The table
      // entries are rounded sums, so a root that is really an edge end lands a rounding step
      // inside the edge about half the time; an exact comparison would count it twice.
      let shellTolerance = pairDistance * ${A};
      for (var node = 0u; node < ${a.nodeCount}u; node++) {
        let value = nodeDistance(source, node);
        if (node == destinationNode || (isFiniteFloat(value) && abs(value - pairDistance) <= shellTolerance)) { shellCount++; }
      }
      for (var edge = 0u; edge < ${a.edgeLengths.length}u; edge++) {
        let first = edges[edgesOffset + 2u * edge];
        let second = edges[edgesOffset + 2u * edge + 1u];
        if (first >= ${a.nodeCount}u || second >= ${a.nodeCount}u) { continue; }
        // Both ends on the shell and the edge tight: the node loop counted two nodes for one
        // location. Take the later one off again, once per node however many edges merge it.
        // Such an edge has no interior root: both candidate roots are within the tolerance of
        // an end.
        let mergedNode = getShellMergedNode(source, edge, pairDistance, shellTolerance);
        if (mergedNode != NO_MERGED_NODE) {
          var isFirstMerge = true;
          for (var earlier = 0u; earlier < edge; earlier++) {
            if (getShellMergedNode(source, earlier, pairDistance, shellTolerance) == mergedNode) {
              isFirstMerge = false;
              break;
            }
          }
          if (isFirstMerge) { shellCount--; }
          continue;
        }
        let length = lengths[lengthsOffset + edge];
        let firstDistance = nodeDistance(source, first);
        let secondDistance = nodeDistance(source, second);
        // Roots of min(firstDistance+s, secondDistance+length-s)=pairDistance, both measured from
        // the first end. A root within the tolerance of an edge end is that node, counted above.
        let fromFirst = pairDistance - firstDistance;
        let fromSecond = length - (pairDistance - secondDistance);
        let interiorEnd = length - shellTolerance;
        let firstInterior = isFiniteFloat(firstDistance) && fromFirst > shellTolerance && fromFirst < interiorEnd;
        let secondInterior = isFiniteFloat(secondDistance) && fromSecond > shellTolerance && fromSecond < interiorEnd;
        if (!isFiniteFloat(firstDistance) || !isFiniteFloat(secondDistance)) {
          // Only one end is reachable in the supplied table: its branch is the whole profile.
          if (firstInterior || secondInterior) { shellCount++; }
          continue;
        }
        // fromSecond - fromFirst is twice the height of the edge profile's peak above pairDistance:
        // positive means two separate roots, about zero one root at the peak, negative none.
        let rootSeparation = fromSecond - fromFirst;
        if (rootSeparation > shellTolerance) {
          shellCount += u32(firstInterior) + u32(secondInterior);
        } else if (rootSeparation >= -shellTolerance && (firstInterior || secondInterior)) {
          shellCount++;
        }
      }
      if (shellCount == 0u) { flags |= 8u; }`:``}
      let sourceIntensity = intensity[intensityOffset + source];
      let destinationIntensity = intensity[intensityOffset + destination];
      if (isFiniteFloat(sourceIntensity) && sourceIntensity > 0.0 &&
          isFiniteFloat(destinationIntensity) && destinationIntensity > 0.0 && shellCount > 0u) {
        let uncorrectedWeight = getScaledQuotient(1.0, sourceIntensity, destinationIntensity, 0);
        if (isFiniteFloat(uncorrectedWeight)) {
          weight = uncorrectedWeight / f32(shellCount);
        } else { flags |= 32u; }
      } else { flags |= 32u; }
      if (!isFiniteFloat(weight)) { flags |= 32u; }
    }
  }
  pairs[pairsOffset + 2u * index] = pairDistance;
  pairs[pairsOffset + 2u * index + 1u] = weight;
  status[statusOffset + index] = flags;`}),o(e,{id:`${r}-finish`,operation:`GPUNetworkInhomogeneousK`,variant:`radius-reduction`,workgroupSize:k,invocationCount:a.radii.length*k,guardIndex:!1,bindings:[{name:`pairs`,view:p,type:`f32`,access:`read`},{name:`pairStatus`,view:m,type:`u32`,access:`read`},{name:`inputStatus`,view:h,type:`u32`,access:`read`},{name:`normalization`,view:a.output.normalization,type:`f32`,access:`read`},{name:`radii`,view:a.radii,type:`f32`,access:`read`},{name:`numerator`,view:a.output.numerator,type:`f32`,access:`read_write`},{name:`result`,view:a.output.k,type:`f32`,access:`read_write`},{name:`status`,view:a.output.status,type:`u32`,access:`read_write`}],declarations:`${u}
${t}
var<workgroup> partialSums: array<f32, ${k}>;
var<workgroup> partialFlags: array<u32, ${k}>;`,body:`let radiusIndex = index / ${k}u;
  let radius = radii[radiiOffset + radiusIndex];
  var partialFlag = 0u;
  var partialSum = 0.0;
  for (var pair = localInvocationIndex; pair < ${c}u; pair += ${k}u) {
    partialFlag |= pairStatus[pairStatusOffset + pair];
    if (pairs[pairsOffset + 2u * pair] <= radius) { partialSum += pairs[pairsOffset + 2u * pair + 1u]; }
  }
  partialSums[localInvocationIndex] = partialSum;
  partialFlags[localInvocationIndex] = partialFlag;
  workgroupBarrier();
  for (var stride = ${k/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
      partialFlags[localInvocationIndex] |= partialFlags[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    var flags = inputStatus[inputStatusOffset] | partialFlags[0];
    let sum = partialSums[0];
    if (!isFiniteFloat(radius) || radius < 0.0) { flags |= 16u; }
    if (radiusIndex > 0u && radius <= radii[radiiOffset + radiusIndex - 1u]) { flags |= 16u; }
    let denominator = normalization[normalizationOffset + 2u];
    var value = 0.0;
    if (isFiniteFloat(sum) && isFiniteFloat(denominator) && denominator > 0.0) {
      value = getScaledQuotient(sum, denominator, 1.0, 0);
    }
    if (!isFiniteFloat(value) || !isFiniteFloat(sum)) { flags |= 32u; }
    let invalid = bitcast<f32>(0x7fc00000u | (radiusIndex & 0u));
    result[resultOffset + radiusIndex] = select(invalid, value, flags == 0u);
    numerator[numeratorOffset + radiusIndex] = select(invalid, sum, flags == 0u);
    status[statusOffset + radiusIndex] = flags;
  }`})]}};function P(e){return[e.eventNodeIds,e.intensity,e.nodeDistances,e.edgeNodes,e.edgeLengths,e.radii]}function F(e){let t=r(e,[`id`,`eventNodeIds`,`intensity`,`nodeDistances`,`nodeCount`,`edgeNodes`,`edgeLengths`,`radii`,`correction`,`normalization`,`maximumPairCount`,`output`]),n=r(t.output,[`k`,`numerator`,`normalization`,`status`]);return{...t,output:n}}var I=[.56,.14,.97,.88],L=32,R=24,z=f({parameters:x,caption:`Inhomogeneous K(r): pair counts weighted by inverse intensity, per radius.`,createInputs:({random:e,world:t})=>{let n=h(e,t,6),r=new Set;for(;r.size<L;)r.add(n.findNearestNode(e()*t.width,e()));return{network:n,world:t,eventNodes:Uint32Array.from(r),edgeLengths:Float32Array.from({length:n.edgeCount},(e,t)=>Math.hypot(n.nodes[n.edgePairs[t*2]*2]-n.nodes[n.edgePairs[t*2+1]*2],n.nodes[n.edgePairs[t*2]*2+1]-n.nodes[n.edgePairs[t*2+1]*2+1])),inset:_(t)}},build(e,t,n){let{network:r}=t,i=p(e,r),a=e.upload(`event-nodes`,`uint32`,t.eventNodes),o=m(e,i,a,r.nodeCount),s=e.allocate(`intensity`,`float32`,L),c=e.allocate(`radii`,`float32`,R),l=e.allocate(`k`,`float32`,R),u=e.allocate(`numerator`,`float32`,R),d=e.allocate(`normalization`,`float32`,3),f=e.allocate(`status`,`uint32`,R);return e.graph.add(new N({eventNodeIds:a.view,intensity:s.view,nodeDistances:o.view,nodeCount:r.nodeCount,edgeNodes:e.upload(`edge-nodes`,`uint32x2`,r.edgePairs).view,edgeLengths:e.upload(`edge-lengths`,`float32`,t.edgeLengths).view,radii:c.view,correction:n.correction===1?`ang`:`none`,output:{k:l.view,numerator:u.view,normalization:d.view,status:f.view}})),{outputs:{k:l,numerator:u,nodes:e.upload(`display-nodes`,`float32x2`,t.inset.transform(r.nodes)),edges:e.upload(`road-edges`,`uint32x2`,r.edgePairs),eventDots:e.upload(`event-dots`,`float32x2`,t.inset.transform(v(r.nodes,t.eventNodes)))},update:e=>{i.costLimit.write(Float32Array.of(8)),c.write(Float32Array.from({length:R},(t,n)=>(n+1)/R*e.radii)),s.write(Float32Array.from(t.eventNodes,n=>1+e.gradient*r.nodes[n*2]/t.world.width))}}},rebuildOn:[`correction`],interaction:{kind:`level`,hint:`read K at a radius`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=y(I,i,e.x,e.y),s={u:e.unitX<I[0]?e.unitX/I[0]:o.u},c=Math.min(23,Math.floor(s.u*R)),l=a(n.k),u=(c+1)/R*r.radii,d=t.eventNodes[0],f=e=>Math.hypot(t.network.nodes[e*2]-i.width/2,t.network.nodes[e*2+1]-.5);for(let e of t.eventNodes)f(e)<f(d)&&(d=e);return{glyphs:[{shape:`curtain`,x:b(I,i,(c+.5)/R)},{shape:`ring`,at:t.inset.toMap(t.network.nodes[d*2],t.network.nodes[d*2+1]),radius:u*t.inset.scale}],readout:`r ${u.toFixed(2)} · K ${l?l[c].toFixed(2):`-`}`}}},draw:({outputs:e})=>[g(e),{layer:`dots`,positions:e.eventDots,radius:4,color:[1,.78,.25,1]},{layer:`chart`,kind:`bars`,rectangle:I,values:e.numerator,range:[0,20],alpha:.35},{layer:`chart`,kind:`line`,rectangle:I,values:e.k,range:[0,2.5],radius:3}]});export{z as default};