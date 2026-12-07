import { env, pipeline } from './transformers.min.js';

const embeddingOptions = { pooling: 'mean', normalize: true };
const batchSize = 8;
const stageIndexes = new Map();
let embed;
let guideExamples;
let projectTypes;
let projectTypeVectors;
let queue = Promise.resolve();

async function prepare(examples, types) {
  guideExamples = examples;
  projectTypes = Object.entries(types);
  const directory = new URL('.', import.meta.url);
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  env.localModelPath = directory.href;
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.wasmPaths = {
    wasm: new URL('ort-wasm-simd-threaded.jsep.wasm', directory).href,
    mjs: new URL('ort-wasm-simd-threaded.jsep.mjs', directory).href
  };
  embed = await pipeline('feature-extraction', 'all-MiniLM-L6-v2', {
    dtype: 'q8',
    device: 'wasm'
  });
}

async function embedAll(texts) {
  const vectors = [];
  for (let start = 0; start < texts.length; start += batchSize) {
    const batch = texts.slice(start, start + batchSize);
    vectors.push(...(await embed(batch, embeddingOptions)).tolist());
  }
  return vectors;
}

async function indexStage(stage) {
  if (stageIndexes.has(stage)) return stageIndexes.get(stage);
  const guides = guideExamples[stage];
  const vectors = await embedAll(guides.flatMap(({ texts }) => texts));
  let offset = 0;
  const indexed = guides.map(({ id, texts }) => {
    const examples = vectors.slice(offset, offset + texts.length);
    offset += texts.length;
    return { id, examples };
  });
  stageIndexes.set(stage, indexed);
  return indexed;
}

function cosine(first, second) {
  // Normalized embeddings make cosine similarity a dot product.
  let score = 0;
  for (let i = 0; i < first.length; i++) score += first[i] * second[i];
  return score;
}

async function respond({ type, examples, projectTypes: types, id, stage, passages }) {
  if (type === 'prepare') {
    await prepare(examples, types);
    self.postMessage({ type: 'ready' });
  } else if (type === 'rank') {
    const index = await indexStage(stage);
    projectTypeVectors ??= await embedAll(projectTypes.map(([, text]) => text));
    const queries = await embedAll(passages);
    const matches = queries.map(query => ({
      guides: Object.fromEntries(index.map(({ id, examples }) =>
        [id, Math.max(...examples.map(vector => cosine(query, vector)))]
      )),
      tags: Object.fromEntries(projectTypes.map(([tag], index) =>
        [tag, cosine(query, projectTypeVectors[index])]
      ))
    }));
    self.postMessage({ type: 'ranked', id, matches });
  }
}

self.addEventListener('message', ({ data }) => {
  queue = queue.then(() => respond(data)).catch(error => {
    self.postMessage({ type: 'error', id: data.id, message: String(error) });
  });
});
