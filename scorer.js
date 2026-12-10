// Resume scorer — the same TF-IDF + cosine similarity as screener.py,
// written as a plain ES module with no imports so it runs in the
// browser and in node. Keep this file and screener.py in step: they
// are meant to give exactly the same score.

// Common English words that say nothing about skills (same list as
// STOP_WORDS in screener.py).
const STOP_WORDS = new Set(`
a about above after again all also am an and any are as at be because
been before being below between both but by can could did do does doing
down during each etc few for from further had has have having he her
here hers him his how i if in into is it its just me more most my no nor
not of off on once only or other our ours out over own same she should
so some such than that the their theirs them then there these they this
those through to too under until up us very was we were what when where
which while who whom why will with would you your yours
`.trim().split(/\s+/));

// A word starts with a letter and may contain digits, + and # (so "c++"
// and "c#" survive). Words shorter than 2 characters are dropped.
const TOKEN = /[a-z][a-z0-9+#]*/g;

export function tokenize(text) {
  const words = String(text).toLowerCase().match(TOKEN) || [];
  return words.filter((word) => word.length >= 2 && !STOP_WORDS.has(word));
}

function countWords(tokens) {
  const counts = new Map();
  for (const word of tokens) counts.set(word, (counts.get(word) || 0) + 1);
  return counts;
}

// Smoothed inverse document frequency:
// idf = ln((1 + N) / (1 + df)) + 1
function buildIdf(documents) {
  const df = new Map();
  for (const tokens of documents) {
    for (const word of new Set(tokens)) df.set(word, (df.get(word) || 0) + 1);
  }
  const idf = new Map();
  for (const [word, count] of df) {
    idf.set(word, Math.log((1 + documents.length) / (1 + count)) + 1);
  }
  return idf;
}

function tfidfVector(tokens, idf) {
  const vector = new Map();
  for (const [word, count] of countWords(tokens)) {
    vector.set(word, count * idf.get(word));
  }
  return vector;
}

// Sorted order so the floating-point sum matches screener.py.
function norm(vector) {
  let sum = 0;
  for (const word of [...vector.keys()].sort()) {
    const value = vector.get(word);
    sum += value * value;
  }
  return Math.sqrt(sum);
}

const byWeight = (a, b) =>
  b.weight - a.weight || (a.term < b.term ? -1 : a.term > b.term ? 1 : 0);

// Compare a resume with a job description. corpusTexts is the small
// reference corpus used for IDF (the four sample documents).
export function score(resumeText, jobText, corpusTexts = []) {
  const resume = tokenize(resumeText);
  const job = tokenize(jobText);

  const documents = [];
  const seen = new Set();
  for (const tokens of [...corpusTexts.map(tokenize), resume, job]) {
    const key = tokens.join(" ");
    if (tokens.length && !seen.has(key)) {
      seen.add(key);
      documents.push(tokens);
    }
  }

  const idf = buildIdf(documents);
  const resumeVec = tfidfVector(resume, idf);
  const jobVec = tfidfVector(job, idf);

  const shared = [...jobVec.keys()].filter((w) => resumeVec.has(w)).sort();
  let dot = 0;
  for (const word of shared) dot += resumeVec.get(word) * jobVec.get(word);
  const length = norm(resumeVec) * norm(jobVec);
  const similarity = length ? dot / length : 0;

  // Matched: ranked by how much each word adds to the similarity.
  const matched = shared
    .map((term) => ({
      term,
      weight: (resumeVec.get(term) * jobVec.get(term)) / length,
    }))
    .sort(byWeight);
  // Missing: job words not in the resume, ranked by their job weight.
  const missing = [...jobVec]
    .filter(([term]) => !resumeVec.has(term))
    .map(([term, weight]) => ({ term, weight }))
    .sort(byWeight);

  return {
    score: Math.floor(similarity * 1000 + 0.5) / 10, // one decimal
    similarity,
    matched,
    missing,
    jobTerms: jobVec.size,
    resumeTerms: resumeVec.size,
  };
}
