"""Resume screener — scores a resume against a job description.

Pure Python standard library: TF-IDF vectors and cosine similarity are
written by hand, no dependencies.

How the score is made
---------------------
1. Tokenise both texts: lowercase, keep words, drop stop-words.
2. Weigh every word with TF-IDF. TF is how often the word appears in
   the document. IDF says how rare the word is across a small reference
   corpus: the four sample documents in `data/` plus the two texts being
   compared. (IDF over only two documents would be close to meaningless,
   see the README.)
3. Cosine similarity between the two weighted vectors, times 100.

It measures keyword overlap. It does not understand what the resume
says. See the README for the limits.

Run it:
    python3 screener.py                                  # sample pairs
    python3 screener.py data/sample_resume_web.txt data/sample_job_frontend.txt
    python3 screener.py my_resume.txt some_job.txt
"""

import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# The reference corpus used for IDF. All four files are made-up samples.
SAMPLE_FILES = [
    "sample_resume_web.txt",
    "sample_resume_ml.txt",
    "sample_job_frontend.txt",
    "sample_job_ml.txt",
]
SAMPLE_PAIRS = [
    ("sample_resume_web.txt", "sample_job_frontend.txt"),
    ("sample_resume_web.txt", "sample_job_ml.txt"),
    ("sample_resume_ml.txt", "sample_job_frontend.txt"),
    ("sample_resume_ml.txt", "sample_job_ml.txt"),
]

TOP_KEYWORDS = 12  # how many matched / missing keywords to show

# Common English words that say nothing about skills. This list is kept
# identical to the one in scorer.js so both give the same score.
STOP_WORDS = set("""
a about above after again all also am an and any are as at be because
been before being below between both but by can could did do does doing
down during each etc few for from further had has have having he her
here hers him his how i if in into is it its just me more most my no nor
not of off on once only or other our ours out over own same she should
so some such than that the their theirs them then there these they this
those through to too under until up us very was we were what when where
which while who whom why will with would you your yours
""".split())

# A word starts with a letter and may contain digits, + and # (so "c++"
# and "c#" survive). Words shorter than 2 characters are dropped.
TOKEN = re.compile(r"[a-z][a-z0-9+#]*")


def tokenize(text):
    """Lowercase, split into words, remove stop-words."""
    return [word for word in TOKEN.findall(text.lower())
            if len(word) >= 2 and word not in STOP_WORDS]


def build_idf(documents):
    """Smoothed inverse document frequency for every word.

    idf = ln((1 + N) / (1 + df)) + 1, where N is the number of documents
    and df is how many of them contain the word. The +1s keep the weight
    positive even for a word that is in every document.
    """
    n = len(documents)
    df = Counter()
    for tokens in documents:
        df.update(set(tokens))
    return {word: math.log((1 + n) / (1 + count)) + 1
            for word, count in df.items()}


def tfidf_vector(tokens, idf):
    """Map each word to (times it appears) x (how rare it is)."""
    return {word: count * idf[word]
            for word, count in Counter(tokens).items()}


def norm(vector):
    # Sorted order so the floating-point sum is the same as in scorer.js.
    return math.sqrt(sum(vector[word] * vector[word] for word in sorted(vector)))


def score(resume_text, job_text, corpus_texts=()):
    """Compare a resume with a job description.

    Returns a dict with the 0-100 score, the matched keywords and the
    job-description keywords missing from the resume.
    """
    resume = tokenize(resume_text)
    job = tokenize(job_text)

    # Reference corpus for IDF: the samples, plus these two texts if
    # they are not already in it.
    documents = []
    seen = set()
    for tokens in [tokenize(text) for text in corpus_texts] + [resume, job]:
        key = " ".join(tokens)
        if tokens and key not in seen:
            seen.add(key)
            documents.append(tokens)

    idf = build_idf(documents)
    resume_vec = tfidf_vector(resume, idf)
    job_vec = tfidf_vector(job, idf)

    shared = sorted(word for word in job_vec if word in resume_vec)
    dot = sum(resume_vec[word] * job_vec[word] for word in shared)
    length = norm(resume_vec) * norm(job_vec)
    similarity = dot / length if length else 0.0

    # Matched: ranked by how much each word adds to the similarity.
    matched = sorted(((word, resume_vec[word] * job_vec[word] / length)
                      for word in shared), key=lambda item: (-item[1], item[0]))
    # Missing: job words not in the resume, ranked by their job weight.
    missing = sorted(((word, weight) for word, weight in job_vec.items()
                      if word not in resume_vec),
                     key=lambda item: (-item[1], item[0]))

    return {
        "score": math.floor(similarity * 1000 + 0.5) / 10,  # one decimal
        "similarity": similarity,
        "matched": matched,
        "missing": missing,
        "job_terms": len(job_vec),
        "resume_terms": len(resume_vec),
    }


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_corpus():
    return [read(os.path.join(DATA_DIR, name)) for name in SAMPLE_FILES]


def print_report(resume_path, job_path, result):
    print(f"Resume: {resume_path}")
    print(f"Job   : {job_path}")
    print(f"Match score: {result['score']:.1f} / 100")
    print(f"Job keywords found in resume: {len(result['matched'])} of "
          f"{result['job_terms']}")
    matched = [word for word, _ in result["matched"][:TOP_KEYWORDS]]
    missing = [word for word, _ in result["missing"][:TOP_KEYWORDS]]
    print(f"Top matched keywords: {', '.join(matched) or '(none)'}")
    print(f"Top missing keywords: {', '.join(missing) or '(none)'}")


def main():
    corpus = load_corpus()

    if len(sys.argv) == 3:
        resume_path, job_path = sys.argv[1], sys.argv[2]
        result = score(read(resume_path), read(job_path), corpus)
        print_report(resume_path, job_path, result)
        return
    if len(sys.argv) != 1:
        print("Usage: python3 screener.py [resume.txt job.txt]")
        sys.exit(1)

    # No arguments: one detailed report, then all four sample pairs.
    resume_name, job_name = SAMPLE_PAIRS[0]
    result = score(read(os.path.join(DATA_DIR, resume_name)),
                   read(os.path.join(DATA_DIR, job_name)), corpus)
    print_report(f"data/{resume_name}", f"data/{job_name}", result)
    print()
    print("All sample pairs:")
    for resume_name, job_name in SAMPLE_PAIRS:
        result = score(read(os.path.join(DATA_DIR, resume_name)),
                       read(os.path.join(DATA_DIR, job_name)), corpus)
        print(f"  {resume_name:<22} vs {job_name:<24} {result['score']:5.1f}")


if __name__ == "__main__":
    main()
