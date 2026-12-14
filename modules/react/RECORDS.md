# Reproducing a React pipeline run

Use `withPipelineRecord` at module scope when users need to save or compare
analysis settings. Each successful run returns its original live output and a
separate serializable intent record from `@luma-contributors/analysis/computation-record`.
Only the explicit scalar metadata and device description are captured. The
wrapper does no GPU readback, timing query, or extra submission.

```tsx
import {
  networkReachabilityPipeline, usePipeline, withPipelineRecord, type NetworkDataset
} from '@luma-contributors/react';

const walkingTimes = withPipelineRecord(networkReachabilityPipeline, {
  id: 'walking-times',
  domain: 'gpu-network',
  implementationRevision: 'walking-model-v2',
  describe: (setup, startNode) => ({
    datasetVersion: 'footways-v4',
    parameters: {startNode, maximumIterations: setup.maximumIterations ?? 'auto'}
  })
});

export function useWalkingTimes(network: NetworkDataset, origin: number) {
  return usePipeline(walkingTimes, {network}, origin);
}
```

Use `result.output` as the result prop of `ReachabilityMap`. Show
`result.record.runId` in an inspector and serialize `result.record` on an
explicit export action. The map's travel time cutoff only affects styling and
can stay outside `describe`. Include all controls that affect computation,
the dataset revision and any random seed. Keep these aligned with
`setupKey` and `inputKey` so a relevant change starts a new run.

- Use the same wrapped pipeline for all consumers. A wrapped definition and its
  original are distinct subscriptions. The wrapped definition preserves the
  underlying setup and input keys for deduplication.
- Equal settings, declared revisions and adapter identity give the same
  comparison `runId`. The ID encodes the domain and operation as a tuple.
  Regenerate records saved with the old identity format before comparing them
  with new runs. A rerun gets a fresh `executionId`. An error during
  metadata validation or execution rejects the run instead of returning a record.
- The record describes one high-level intent operation. It contains neither
  the compiled graph schedule nor the dataset. To replay a result, retain the
  corresponding dataset version and implementation. The original output
  buffers retain their normal session lifetimes.
