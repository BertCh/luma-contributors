var e={nearshoreWavePhase:{id:1314084688,word:`key`},counterRandomStream:{id:1129468721,word:`counter`},pointCloudPlaneProposal:{id:1347178053,word:`counter`},forestBootstrap:{id:1178751828,word:`counter`},ensembleReliabilityRankTie:{id:1163021396,word:`key`},fittingMinibatchOrder:{id:1179210829,word:`counter`},gaussianRandomField:{id:1196574257,word:`key`},segregationPairedExchange:{id:604,word:`key`},lineIntegralConvolutionNoise:{id:1,word:`key`},streamlinesJitter:{id:2,word:`key`},randomPointsOnLine:{id:3,word:`key`},particleAdvectionSpawn:{id:4,word:`key`},particleAdvectionDrop:{id:5,word:`key`},cellularAutomaton:{id:1128614988,word:`key`},neuralCellularAutomatonUpdate:{id:1313030449,word:`key`},imageFeatureMatchAffineHypothesis:{id:1480999250,word:`key`},viewFactorRays:{id:1380014387,word:`key`},physarumSteering:{id:1346918739,word:`key`},dotDensityRemainder:{id:6,word:`key`},dotDensityCandidate:{id:7,word:`key`},maxPRegionsSeedOrder:{id:8,word:`key`},minimumBoundsCircleShuffle:{id:1464159322,word:`key`},ripleyEnvelopeSimulation:{id:1380536390,word:`key`},conditionalGaussianSimulation:{id:1128747849,word:`key`},splatToPointCloud:{id:1397771347,word:`key`},splatSimulateLiDAR:{id:1397508420,word:`key`},spatialBalancedSampling:{id:1396855632,word:`key`},poissonDiskSampling:{id:1346655051,word:`key`},continuousSpatialSampling:{id:1129534288,word:`key`},spatialWeightsTracesProbeKey:{id:1414676803,word:`key`},spatialWeightsTracesProbeCounter:{id:1347571522,word:`counter`},permutationShuffle:{id:1510693387,word:`counter`},knoxTestShuffle:{id:1263423320,word:`counter`},mantelTestShuffle:{id:1296125524,word:`counter`},geographicallyWeightedRegressionNonstationarityShuffle:{id:1196905038,word:`counter`},localPermutationTest:{id:68769,word:`counter`},spatialScanStatistic:{id:1554470727,word:`counter`},expectationBasedScan:{id:1161970515,word:`counter`},spaceTimeDiggleShuffle:{id:1145653063,word:`counter`},networkKFunction:{id:1262900558,word:`counter`},networkLouvainVisitOrder:{id:1280267606,word:`key`},spatialCrossValidationBlockOrder:{id:1179601988,word:`key`},kMeansPlusPlusSeeding:{id:1263358032,word:`key`}},t=3528531795,n=3449720151,r=2654435769,i=3144134277,a=`
fn philoxMulHiLo(a: u32, b: u32) -> vec2<u32> {
  let aLow = a & 0xffffu;
  let aHigh = a >> 16u;
  let bLow = b & 0xffffu;
  let bHigh = b >> 16u;
  let lowLow = aLow * bLow;
  let highLow = aHigh * bLow;
  let lowHigh = aLow * bHigh;
  let highHigh = aHigh * bHigh;
  let middle = (lowLow >> 16u) + (highLow & 0xffffu) + (lowHigh & 0xffffu);
  let high = highHigh + (highLow >> 16u) + (lowHigh >> 16u) + (middle >> 16u);
  return vec2<u32>(high, a * b);
}

// The low word below (2^32 mod bound) belongs to a short residue interval. The caller
// retries with a fresh address when the result is bound. Requires a positive bound.
fn philoxBelow(word: u32, bound: u32) -> u32 {
  let product = philoxMulHiLo(word, bound);
  let threshold = (0u - bound) % bound;
  return select(product.x, bound, product.y < threshold);
}

fn philoxRound(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let product0 = philoxMulHiLo(${t}u, counter.x);
  let product1 = philoxMulHiLo(${n}u, counter.z);
  return vec4<u32>(
    product1.x ^ counter.y ^ key.x,
    product1.y,
    product0.x ^ counter.w ^ key.y,
    product0.y
  );
}

fn philox4x32(counterIn: vec4<u32>, keyIn: vec2<u32>) -> vec4<u32> {
  var counter = counterIn;
  var key = keyIn;
  for (var roundIndex = 0u; roundIndex < 9u; roundIndex = roundIndex + 1u) {
    counter = philoxRound(counter, key);
    key = key + vec2<u32>(${r}u, ${i}u);
  }
  return philoxRound(counter, key);
}

fn philoxUnitFloat(word: u32) -> f32 {
  return f32(word >> 8u) * (1.0 / 16777216.0);
}

// Uniform in the open interval (0, 1), for log() and inverse-CDF draws. The top 23 bits plus one
// half are exact in f32, so the result lies in [2^-24, 1 - 2^-24] and neither end is reachable.
// (The 24-bit form (f32(word >> 8u) + 0.5) / 16777216.0 rounds to exactly 1.0 for the largest word.)
fn philoxOpenUnitFloat(word: u32) -> f32 {
  return (f32(word >> 9u) + 0.5) * (1.0 / 8388608.0);
}
`;function o(e,t){let n=e&65535,r=e>>>16,i=t&65535,a=t>>>16,o=n*i,s=r*i,c=n*a,l=r*a,u=(o>>>16)+(s&65535)+(c&65535);return[l+(s>>>16)+(c>>>16)+(u>>>16)>>>0,Math.imul(e,t)>>>0]}function s(e,a){let s=e[0]>>>0,c=e[1]>>>0,l=e[2]>>>0,u=e[3]>>>0,d=a[0]>>>0,f=a[1]>>>0;for(let e=0;e<10;e++){e>0&&(d=d+r>>>0,f=f+i>>>0);let[a,p]=o(t,s),[m,h]=o(n,l),g=(m^c^d)>>>0,_=(a^u^f)>>>0;s=g,c=h,l=_,u=p}return[s,c,l,u]}function c(e){return(e>>>8)/16777216}function l(e){return((e>>>9)+.5)/8388608}export{c as a,l as i,a as n,s as r,e as t};