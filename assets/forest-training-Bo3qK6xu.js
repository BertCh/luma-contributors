import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,t as n}from"./gpu-forest-inference-BpnurNju.js";import{n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,N as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./validate-writable-import-handles-G4nkyxoD.js";import{b as h,d as g,o as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as y,i as b,p as x}from"./wgsl-common-BKrfDSni.js";import{n as S,t as C}from"./philox-random-CF1QEW4n.js";import{n as w}from"./uint64-wgsl-j3I60ZlC.js";import{n as T}from"./define-run-CmSjKmXo.js";import{B as E,V as D}from"./pointer-overlay-BrluZLp7.js";import{o as O}from"./text-fVlFSh6m.js";import{Hh as k}from"./entry-preview-BpX85BBF.js";var A=`forest-training`,j=`GPUForestTraining`,M=1048576,N=2048,P=4194304;function F(e,t=0){return u(A,`seed`,e,0,4294967295),u(A,`scenario`,t,0,4294967295),Uint32Array.of(e,t)}function I(e){let t=(e.binCount+1)*e.outputCount;return Array.from({length:e.maximumDepth+1},(n,r)=>{let i=2**r,a=r===e.maximumDepth,o=a?1:e.featureCount,s=i*e.treeCount;return{start:i-1,width:i,terminal:a,featureCount:o,nodeCount:s,histogramWordCount:s*o*t}})}var ee=`
const MISSING: u32 = 0xffffffffu;
const NODE_WORDS: u32 = 6u;
const TREE_WORDS: u32 = 4u;
const DRAW_WORDS: u32 = 3u;
const CANDIDATE_WORDS: u32 = 4u;
`,te=`
  let nodeBase = nodesOffset + index * NODE_WORDS;
  nodes[nodeBase] = MISSING;
  nodes[nodeBase + 1u] = MISSING;
  nodes[nodeBase + 2u] = MISSING;
  nodes[nodeBase + 3u] = 0u;
  nodes[nodeBase + 4u] = 0u;
  nodes[nodeBase + 5u] = index % SLOTS_PER_TREE;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    leafValues[leafValuesOffset + index * OUTPUT_COUNT + classIndex] = 0.0;
  }
  if (index < TREE_COUNT) {
    let treeBase = treesOffset + index * TREE_WORDS;
    trees[treeBase] = index * SLOTS_PER_TREE;
    trees[treeBase + 1u] = (index + 1u) * SLOTS_PER_TREE;
    trees[treeBase + 2u] = bitcast<u32>(1.0 / f32(TREE_COUNT));
    trees[treeBase + 3u] = 0u;
  }
`;function ne(){return`${S}
fn getBootstrapRow(drawIndex: u32, treeIndex: u32) -> u32 {
  let key = vec2<u32>(seedWords[seedWordsOffset], seedWords[seedWordsOffset + 1u]);
  for (var blockIndex = 0u; blockIndex < 2u; blockIndex++) {
    let randomWords = philox4x32(
      vec4<u32>(drawIndex, treeIndex, blockIndex, ${C.forestBootstrap.id}u), key
    );
    for (var lane = 0u; lane < 4u; lane++) {
      let row = philoxBelow(randomWords[lane], ROW_COUNT);
      if (row < ROW_COUNT) { return row; }
    }
  }
  return MISSING;
}
`}function re(e){return`
  let drawBase = drawsOffset + index * DRAW_WORDS;
  let sourceRow = ${e?`bootstrapRows[bootstrapRowsOffset + index]`:`getBootstrapRow(index % BOOTSTRAP_ROW_COUNT, index / BOOTSTRAP_ROW_COUNT)`};
  var classIndex = MISSING;
  if (sourceRow < ROW_COUNT) {
    classIndex = labels[labelsOffset + sourceRow];
  }
  let usable = classIndex < OUTPUT_COUNT;
  draws[drawBase] = sourceRow;
  draws[drawBase + 1u] = classIndex;
  draws[drawBase + 2u] = select(MISSING, 0u, usable);
  if (!usable) {
    atomicAdd(&progress[progressOffset], 1u);
    let treeIndex = index / BOOTSTRAP_ROW_COUNT;
    // Empty the range so inference rejects it before loading a node or doing score arithmetic.
    // All rejected draws of the same tree store the same root.
    atomicStore(&trees[treesOffset + treeIndex * TREE_WORDS + 1u], treeIndex * SLOTS_PER_TREE);
  }
`}var L=`
  let drawIndex = index / LEVEL_FEATURE_COUNT;
  let drawBase = drawsOffset + drawIndex * DRAW_WORDS;
  let localNode = draws[drawBase + 2u];
  // Invalid or stopped draws never touch the source features or histogram.
  if (localNode == MISSING) { return; }
  let sourceRow = draws[drawBase];
  let classIndex = draws[drawBase + 1u];
  let featureIndex = index % LEVEL_FEATURE_COUNT;
  let treeIndex = drawIndex / BOOTSTRAP_ROW_COUNT;
  let frontierNode = treeIndex * LEVEL_WIDTH + localNode - LEVEL_START;
  let featureBin = min(bins[binsOffset + featureIndex * ROW_COUNT + sourceRow], BIN_COUNT);
  let featureBase = (frontierNode * LEVEL_FEATURE_COUNT + featureIndex) * WORDS_PER_FEATURE;
  atomicAdd(&histogram[histogramOffset + featureBase + featureBin * OUTPUT_COUNT + classIndex], 1u);
`,R=`
${w}
fn betterSplit(numerator: u32, denominator: u32, bestNumerator: u32, bestDenominator: u32) -> bool {
  return isLessUint64(
    multiplyUint32Wide(bestNumerator, denominator),
    multiplyUint32Wide(numerator, bestDenominator)
  );
}
`,z=`
fn readForestClassTotal(featureBase: u32, classIndex: u32) -> u32 {
  var total = 0u;
  for (var binIndex = 0u; binIndex <= BIN_COUNT; binIndex++) {
    total += histogram[featureBase + binIndex * OUTPUT_COUNT + classIndex];
  }
  return total;
}
`,B=`
  let candidateBase = candidatesOffset + index * CANDIDATE_WORDS;
  candidates[candidateBase] = 0u;
  candidates[candidateBase + 1u] = 1u;
  candidates[candidateBase + 2u] = 0u;
  candidates[candidateBase + 3u] = 0u;

  let featureBase = histogramOffset + index * WORDS_PER_FEATURE;
  let missingBase = featureBase + BIN_COUNT * OUTPUT_COUNT;
  // The histogram binding length is a runtime value. Limit the local table fill to the
  // classes with a complete histogram, including the last (missing) bin.
  let classLimit = min(OUTPUT_COUNT, arrayLength(&histogram) - missingBase);
  var totalByClass: array<u32, OUTPUT_COUNT>;
  var presentPrefix: array<u32, OUTPUT_COUNT>;
  var total = 0u;
  var parentSquares = 0u;
  for (var classIndex = 0u; classIndex < classLimit; classIndex++) {
    let classCount = readForestClassTotal(featureBase, classIndex);
    totalByClass[classIndex] = classCount;
    total += classCount;
    parentSquares += classCount * classCount;
  }
  // Covers empty and pure nodes. WGSL zero-initializes the local prefix.
  if (parentSquares == total * total) { return; }

  var bestNumerator = 0u;
  var bestDenominator = 1u;
  var bestBin = 0u;
  var bestMissingLeft = 0u;
  for (var binIndex = 0u; binIndex < BIN_COUNT; binIndex++) {
    for (var classIndex = 0u; classIndex < classLimit; classIndex++) {
      presentPrefix[classIndex] += histogram[featureBase + binIndex * OUTPUT_COUNT + classIndex];
    }
    // The last bin can split present versus missing; empty children are always rejected.
    for (var missingLeft = 0u; missingLeft < 2u; missingLeft++) {
      var leftTotal = 0u;
      var leftSquares = 0u;
      var rightSquares = 0u;
      for (var classIndex = 0u; classIndex < classLimit; classIndex++) {
        let left = presentPrefix[classIndex] + missingLeft * histogram[missingBase + classIndex];
        let right = totalByClass[classIndex] - left;
        leftTotal += left;
        leftSquares += left * left;
        rightSquares += right * right;
      }
      let rightTotal = total - leftTotal;
      if (leftTotal == 0u || rightTotal == 0u) { continue; }
      // Weighted child purity: sum(leftClass^2)/leftTotal + sum(rightClass^2)/rightTotal.
      // Its numerator is <= total*leftTotal*rightTotal <= total^3/4. Denominator <= total^2/4.
      let numerator = leftSquares * rightTotal + rightSquares * leftTotal;
      let denominator = leftTotal * rightTotal;
      let positiveGain = isLessUint64(
        multiplyUint32Wide(parentSquares, denominator),
        multiplyUint32Wide(numerator, total)
      );
      if (positiveGain && betterSplit(numerator, denominator, bestNumerator, bestDenominator)) {
        bestNumerator = numerator;
        bestDenominator = denominator;
        bestBin = binIndex;
        bestMissingLeft = missingLeft;
      }
    }
  }
  candidates[candidateBase] = bestNumerator;
  candidates[candidateBase + 1u] = bestDenominator;
  candidates[candidateBase + 2u] = bestBin;
  candidates[candidateBase + 3u] = bestMissingLeft;
`,V=`
  var bestNumerator = 0u;
  var bestDenominator = 1u;
  var bestFeature = 0u;
  var bestBin = 0u;
  var bestMissingLeft = 0u;
  for (var featureIndex = 0u; featureIndex < LEVEL_FEATURE_COUNT; featureIndex++) {
    let candidateBase = candidatesOffset + (index * LEVEL_FEATURE_COUNT + featureIndex) * CANDIDATE_WORDS;
    let numerator = candidates[candidateBase];
    let denominator = candidates[candidateBase + 1u];
    if (betterSplit(numerator, denominator, bestNumerator, bestDenominator)) {
      bestNumerator = numerator;
      bestDenominator = denominator;
      bestFeature = featureIndex;
      bestBin = candidates[candidateBase + 2u];
      bestMissingLeft = candidates[candidateBase + 3u];
    }
  }
  if (bestNumerator != 0u) {
    let nodeBase = nodesOffset + globalNode * NODE_WORDS;
    let leftChild = treeBase + 2u * localNode + 1u;
    nodes[nodeBase] = bestFeature;
    nodes[nodeBase + 1u] = leftChild;
    nodes[nodeBase + 2u] = leftChild + 1u;
    nodes[nodeBase + 3u] = bitcast<u32>(f32(bestBin));
    nodes[nodeBase + 4u] = 2u | bestMissingLeft;
    nodes[nodeBase + 5u] = MISSING;
    atomicStore(&progress[progressOffset + 1u], 1u);
    return;
  }
`;function H(e){return`
  let localNode = LEVEL_START + index % LEVEL_WIDTH;
  let treeBase = (index / LEVEL_WIDTH) * SLOTS_PER_TREE;
  let globalNode = treeBase + localNode;
  ${e?``:V}
  let featureBase = histogramOffset + index * LEVEL_FEATURE_COUNT * WORDS_PER_FEATURE;
  var total = 0u;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    total += readForestClassTotal(featureBase, classIndex);
  }
  if (total == 0u) { return; }
  let leafBase = leafValuesOffset + globalNode * OUTPUT_COUNT;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    leafValues[leafBase + classIndex] = f32(readForestClassTotal(featureBase, classIndex)) / f32(total);
  }
`}var U=`
  let drawBase = drawsOffset + index * DRAW_WORDS;
  let localNode = draws[drawBase + 2u];
  if (localNode == MISSING) { return; }
  let treeBase = (index / BOOTSTRAP_ROW_COUNT) * SLOTS_PER_TREE;
  let nodeBase = nodesOffset + (treeBase + localNode) * NODE_WORDS;
  let featureIndex = nodes[nodeBase];
  if (featureIndex == MISSING) {
    draws[drawBase + 2u] = MISSING;
    return;
  }
  let sourceRow = draws[drawBase];
  let featureBin = bins[binsOffset + featureIndex * ROW_COUNT + sourceRow];
  let threshold = u32(bitcast<f32>(nodes[nodeBase + 3u]));
  let missingLeft = (nodes[nodeBase + 4u] & 1u) != 0u;
  let goLeft = select(featureBin <= threshold, missingLeft, featureBin >= BIN_COUNT);
  let child = nodes[nodeBase + select(2u, 1u, goLeft)];
  draws[drawBase + 2u] = child - treeBase;
`,W=`
  let rejected = progress[progressOffset];
  complete[completeOffset] = select(0u, 1u, rejected == 0u);
  invalidCount[invalidCountOffset] = rejected;
  inferenceParameters[inferenceParametersOffset] = 1.0;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    inferenceParameters[inferenceParametersOffset + 1u + classIndex] = 0.0;
  }
`;function G(e,t,n,r,i){let{drawCount:a,candidateCount:o,histogramWordCount:s}=i,{output:c,bootstrapRows:l,parameters:u,binEdges:d}=n,f=j,p=(n,r)=>h(e,`${t}-internal-${n}`,`uint32`,r),m=p(`draws`,a*3),S=p(`histogram`,s),C=p(`progress`,2),w=o>0?p(`split-candidates`,o*4):void 0,T=I(n),E=_(e,{id:`${t}-internal-level-dispatch`,operation:f,shapes:[[a,64],...T.flatMap(e=>{let t=[e.histogramWordCount,a*e.featureCount,e.nodeCount];return e.terminal||t.push(e.nodeCount*e.featureCount),t.map(e=>[e,64])})]}),D=[],O=(n,r)=>{D.push(v(e,{id:`${t}-${n}`,operation:f,variant:n.replace(/-depth-\d+$/,``),workgroupSize:64,...r}))},k=g,A=`${ee}
const ROW_COUNT: u32 = ${n.rowCount}u;
const BIN_COUNT: u32 = ${n.binCount}u;
const OUTPUT_COUNT: u32 = ${n.outputCount}u;
const TREE_COUNT: u32 = ${r.treeCount}u;
const SLOTS_PER_TREE: u32 = ${r.nodeCount/r.treeCount}u;
const BOOTSTRAP_ROW_COUNT: u32 = ${n.bootstrapRowCount}u;
const WORDS_PER_FEATURE: u32 = ${(n.binCount+1)*n.outputCount}u;
`;O(`initialize`,{bindings:[k(`nodes`,c.nodes,`read_write`),k(`trees`,c.trees,`read_write`),k(`leafValues`,c.leafValues,`read_write`),k(`progress`,C,`read_write`),E.binding],invocationCount:r.nodeCount,declarations:A,body:`${te}
if (index == 0u) {
  progress[progressOffset] = 0u;
  progress[progressOffset + 1u] = 0u;
  ${E.armWGSL}
}`}),O(`prepare-draws`,{bindings:[k(`draws`,m,`read_write`),k(`labels`,n.labels),k(`progress`,C,`atomic`),k(`trees`,c.trees,`atomic`),l?k(`bootstrapRows`,l):k(`seedWords`,u)],invocationCount:a,declarations:A+(l?``:ne()),body:re(!!l)});for(let[e,t]of T.entries()){let r=1+4*e,i=`${A}
const LEVEL_START: u32 = ${t.start}u;
const LEVEL_WIDTH: u32 = ${t.width}u;
const LEVEL_FEATURE_COUNT: u32 = ${t.featureCount}u;
`;O(`clear-histogram-depth-${e}`,{...E.getGate(r),bindings:[k(`histogram`,S,`read_write`)],invocationCount:t.histogramWordCount,body:`histogram[histogramOffset + index] = 0u;`}),O(`tally-histogram-depth-${e}`,{...E.getGate(r+1),bindings:[k(`draws`,m),k(`bins`,n.featureBins),k(`histogram`,S,`atomic`)],invocationCount:a*t.featureCount,declarations:i,body:L}),t.terminal||O(`evaluate-splits-depth-${e}`,{...E.getGate(r+3),bindings:[k(`histogram`,S),k(`candidates`,w,`read_write`)],invocationCount:t.nodeCount*t.featureCount,declarations:i+z+R,body:B}),O(`finalize-level-depth-${e}`,{...E.getGate(r+2),bindings:[k(`histogram`,S),k(`leafValues`,c.leafValues,`read_write`),...t.terminal?[]:[k(`nodes`,c.nodes,`read_write`),k(`candidates`,w),k(`progress`,C,`atomic`)]],invocationCount:t.nodeCount,declarations:i+z+(t.terminal?``:R),body:H(t.terminal)}),t.terminal||(O(`advance-level-depth-${e}`,{bindings:[k(`progress`,C,`read_write`),E.binding],invocationCount:1,body:`
if (progress[progressOffset + 1u] == 0u) {
  ${E.disarmWGSL}
}
progress[progressOffset + 1u] = 0u;`}),O(`route-draws-depth-${e}`,{...E.getGate(0),bindings:[k(`draws`,m,`read_write`),k(`bins`,n.featureBins),k(`nodes`,c.nodes)],invocationCount:a,declarations:A,body:U}))}return d&&n.binCount>1&&O(`validate-bin-edges`,{bindings:[k(`binEdges`,d),k(`progress`,C,`atomic`)],invocationCount:d.length,declarations:b+y+x,body:`
let boundary = binEdges[binEdgesOffset + index];
let key = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(boundary));
var invalid = !isFiniteValue(boundary);
if (index % ${n.binCount-1}u != 0u) {
  let prior = binEdges[binEdgesOffset + index - 1u];
  invalid = invalid || key <= getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(prior));
}
if (invalid) { atomicAdd(&progress[progressOffset], 1u); }`}),d&&n.maximumDepth>0&&O(`publish-raw-thresholds`,{bindings:[k(`nodes`,c.nodes,`read_write`),...n.binCount>1?[k(`binEdges`,d)]:[]],invocationCount:r.nodeCount,declarations:A,body:`
let nodeBase = nodesOffset + index * NODE_WORDS;
let feature = nodes[nodeBase];
if (feature == MISSING) { return; }
let splitBin = u32(bitcast<f32>(nodes[nodeBase + 3u]));
// The final bin only distinguishes finite inputs from missing inputs.
nodes[nodeBase + 3u] = 0x7f800000u;
${n.binCount>1?`if (splitBin < BIN_COUNT - 1u) {
  nodes[nodeBase + 3u] = bitcast<u32>(binEdges[binEdgesOffset + feature * (BIN_COUNT - 1u) + splitBin]);
  nodes[nodeBase + 4u] |= 16u;
}`:``}`}),O(`publish`,{bindings:[k(`progress`,C),k(`complete`,c.status.complete,`read_write`),k(`invalidCount`,c.status.invalidCount,`read_write`),k(`inferenceParameters`,c.parameters,`read_write`)],invocationCount:1,declarations:A,body:W}),D}var K=class{id;model;estimatedCommandNodeCount;props;inputViews;outputViews;histogramWordCount;constructor(n){let a=r(n,[`id`,`rowCount`,`featureCount`,`binCount`,`outputCount`,`treeCount`,`bootstrapRowCount`,`maximumDepth`,`featureBins`,`binEdges`,`labels`,`bootstrapRows`,`parameters`,`output`]),s=a.id??`forest-training`;this.id=s;let{rowCount:h,featureCount:g,binCount:_,outputCount:v,treeCount:y,bootstrapRowCount:b,maximumDepth:x}=a;u(s,`rowCount`,h,1,M),u(s,`featureCount`,g,1,32),u(s,`binCount`,_,1,32),u(s,`outputCount`,v,1,32),u(s,`treeCount`,y,1,64),u(s,`bootstrapRowCount`,b,1,N),u(s,`maximumDepth`,x,0,8),e(s,a.bootstrapRows!==void 0!=(a.parameters!==void 0),`provide exactly one of bootstrapRows and parameters`);let S=y*(2**(x+1)-1);this.model=Object.freeze({featureCount:g,treeCount:y,nodeCount:S,outputCount:v,maximumDepth:x,task:`classification`,transform:`identity`});let C=I(a);this.histogramWordCount=Math.max(...C.map(e=>e.histogramWordCount)),l(s,`treeCount, maximumDepth, featureCount, binCount and outputCount histogram words`,this.histogramWordCount,P),this.estimatedCommandNodeCount=6+6*x+(a.binEdges===void 0?0:2),f(s,this.estimatedCommandNodeCount),e(s,a.output!=null,`output must provide nodes, trees, leafValues, parameters and status`);let w=r(a.output,[`nodes`,`trees`,`leafValues`,`parameters`,`status`]);e(s,w.status!=null&&typeof w.status==`object`,`output.status must provide complete and invalidCount`);let T=i(s,w.status,[`complete`,`invalidCount`]),E=Object.freeze({...w,status:T});this.props=Object.freeze({...a,output:E});for(let[e,n,r,i]of[[`featureBins`,a.featureBins,`uint32`,h*g],...a.binEdges===void 0?[]:[[`binEdges`,a.binEdges,`float32`,g*(_-1)]],[`labels`,a.labels,`uint32`,h],...a.bootstrapRows===void 0?[[`parameters`,a.parameters,`uint32`,2]]:[[`bootstrapRows`,a.bootstrapRows,`uint32`,y*b]],[`output.nodes`,E.nodes,`uint32`,S*6],[`output.trees`,E.trees,`uint32`,y*4],[`output.leafValues`,E.leafValues,`float32`,S*v],[`output.parameters`,E.parameters,`float32`,t(v)],[`output.status.complete`,T.complete,`uint32`,1],[`output.status.invalidCount`,T.invalidCount,`uint32`,1]])d(n,[r],`${s} ${e}`),c(s,e,n,i);this.inputViews={featureBins:a.featureBins,binEdges:a.binEdges,labels:a.labels,bootstrapRows:a.bootstrapRows,parameters:a.parameters},this.outputViews={"output.nodes":E.nodes,"output.trees":E.trees,"output.leafValues":E.leafValues,"output.parameters":E.parameters,"output.status.complete":T.complete,"output.status.invalidCount":T.invalidCount},p(s,this.outputViews,this.inputViews),o(s,this.outputViews,{separateDispatches:!0}),o(s,{"output.nodes":E.nodes,"output.trees":E.trees,"output.leafValues":E.leafValues},{strictAlignedBindings:!0}),o(s,{"output.parameters":E.parameters,"output.status.complete":T.complete,"output.status.invalidCount":T.invalidCount},{strictAlignedBindings:!0}),m(s,this.outputViews,this.inputViews)}getCommandNodes(e){let{id:t,props:n,model:r,histogramWordCount:i}=this,{limits:o}=e.device,c=n.treeCount*n.bootstrapRowCount,u=n.maximumDepth===0?0:n.treeCount*2**(n.maximumDepth-1)*n.featureCount;a(e,t,{...this.inputViews,...this.outputViews}),l(t,`storage bindings per kernel`,5,o.maxStorageBuffersPerShaderStage),l(t,`workgroupSize`,64,o.maxComputeWorkgroupSizeX),l(t,`workgroupSize`,64,o.maxComputeInvocationsPerWorkgroup);let d=Math.max(i,c*(n.maximumDepth===0?1:n.featureCount),r.nodeCount);l(t,`workgroups per dispatch`,Math.ceil(d/64),o.maxComputeWorkgroupsPerDimension**3);for(let[r,a]of[[`histogram scratch`,i],[`draw scratch`,c*3],[`split candidate scratch`,u*4],[`progress scratch`,2],[`dispatch gate scratch`,3*(4+4*n.maximumDepth)]]){let n=a*Uint32Array.BYTES_PER_ELEMENT;s(e.device,t,r,n,`reduce treeCount, maximumDepth, featureCount, binCount, outputCount or bootstrapRowCount`),l(t,`${r} byteLength`,n,o.maxBufferSize)}return G(e,t,n,r,{drawCount:c,candidateCount:u,histogramWordCount:i})}},q=8,J=q**2,Y=2,X=3,Z=3,Q=[.04,.15,.48,.91],$=[.52,.15,.96,.91],ie=T({parameters:k,createInputs({seed:e}){let t=new Uint32Array(128),n=new Uint32Array(J);for(let e=0;e<J;e++){let r=e%q,i=Math.floor(e/q),a=r===7;t[e]=a?4294967295:r,t[J+e]=i,n[e]=a?2:Number(r>=3&&i>=2&&i<=5)}return{featureBins:t,labels:n,queryFeatures:Float32Array.from(t,e=>e<q?2*e+10:NaN),binEdges:Float32Array.from({length:14},(e,t)=>t%7*2+11),seed:e}},rebuildOn:[`maximumDepth`,`bootstrapRowCount`],build(e,r,{maximumDepth:i,bootstrapRowCount:a}){let o=Z*(2**(i+1)-1),s=e.upload(`labels`,`uint32`,r.labels),c={nodes:e.allocate(`nodes`,`uint32`,o*6).view,trees:e.allocate(`trees`,`uint32`,Z*4).view,leafValues:e.allocate(`leaf-values`,`float32`,o*X).view,parameters:e.allocate(`inference-parameters`,`float32`,t(X)).view},l=new K({rowCount:J,featureCount:Y,binCount:q,outputCount:X,treeCount:Z,maximumDepth:i,bootstrapRowCount:a,featureBins:e.upload(`feature-bins`,`uint32`,r.featureBins).view,binEdges:e.upload(`bin-edges`,`float32`,r.binEdges).view,labels:s.view,parameters:e.upload(`bootstrap-key`,`uint32`,F(r.seed)).view,output:{...c,status:{complete:e.allocate(`complete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}}});e.graph.add(l);let u=e.allocate(`predictions`,`float32`,J),d=e.allocate(`scores`,`float32`,192);return e.graph.add(new n({...c,model:l.model,rowCount:J,featureLayout:`feature-major`,features:e.upload(`query-features`,`float32`,r.queryFeatures).view,output:{predictions:u.view,scores:d.view,validity:e.allocate(`validity`,`uint32`,J).view}})),{outputs:{labels:s,predictions:u,scores:d}}},interaction:{kind:`probe`,hint:`inspect a prediction`,rest:[.72,.45],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=O(r,Q),o=O(r,$),s=e.x<r.width/2?a:o,{column:c,row:l,index:u}=E(q,q,s,e.x,e.y),d=i(n.predictions)?.[u],f=i(n.scores),p=d===void 0?void 0:f?.[u*X+d],m=t.labels[u];return{spotlight:null,glyphs:[a,o].map(e=>({shape:`crosshair`,at:D(q,q,e,c,l)})),readout:p===void 0?`Training label ${m}`:`Label ${m} → class ${d} (${Math.round(p*100)}%)`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.labels,columns:q,rows:q,range:[0,2],ramp:`sequential`,panel:Q},{layer:`raster`,values:e.predictions,columns:q,rows:q,range:[0,2],ramp:`categorical`,panel:$}],caption:`Synthetic training labels on the left, forest predictions on the right.`});export{ie as default};