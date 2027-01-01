/* Client-side TF-IDF + LogisticRegression triage inference.
   Mirrors sklearn's TfidfVectorizer(lowercase=True, ngram_range=(1,2),
   sublinear_tf=True, norm="l2") + LogisticRegression. */

export function features(text, vectorizer) {
  const normalized = vectorizer.lowercase ? text.toLowerCase() : text;
  const tokens = normalized.match(/[\p{L}\p{N}_]{2,}/gu) || [];
  const grams = [];
  const maxN = vectorizer.ngram_range[1];
  for (let n = 1; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) {
      grams.push(tokens.slice(i, i + n).join(" "));
    }
  }
  return grams;
}

export function predict(text, model) {
  const { vectorizer, classifier } = model;
  const counts = new Map();
  for (const gram of features(text, vectorizer)) {
    counts.set(gram, (counts.get(gram) || 0) + 1);
  }

  const values = new Map();
  let normSq = 0;
  for (const [term, count] of counts) {
    const idx = vectorizer.vocab[term];
    if (idx === undefined) continue;
    const tf = vectorizer.sublinear_tf ? 1 + Math.log(count) : count;
    const value = tf * vectorizer.idf[idx];
    values.set(idx, value);
    normSq += value * value;
  }
  const norm = vectorizer.norm === "l2" ? Math.sqrt(normSq) : 1;

  const logits = classifier.intercept.slice();
  for (const [idx, value] of values) {
    const x = norm > 0 ? value / norm : 0;
    for (let c = 0; c < logits.length; c++) {
      logits[c] += classifier.coef[c][idx] * x;
    }
  }

  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  let best = 0;
  for (let c = 1; c < exps.length; c++) {
    if (exps[c] > exps[best]) best = c;
  }
  const label = classifier.labels[best];
  const [severity, rootCause] = label.split("::");
  return {
    severity,
    rootCause,
    label,
    confidence: exps[best] / sumExp,
    runbook: model.runbooks[rootCause],
  };
}
