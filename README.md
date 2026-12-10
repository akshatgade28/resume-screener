# Resume Screener

Scores how well a resume matches a job description, and shows which of
the job's keywords the resume has and which it is missing. I wrote the
scoring twice: once in pure Python for the command line, and once in
JavaScript for a small React page that runs fully in the browser. Both
give the same score.

Live demo: https://akshatgade28.github.io/resume-screener/ (once GitHub Pages is enabled)

## What it does

- Turns both texts into keywords (lowercase, common "stop-words" removed)
- Weighs the keywords with TF-IDF and compares the two with cosine similarity
- Gives a match score from 0 to 100
- Lists the matched keywords and the job keywords missing from the resume
- Web page: two text boxes, "Load sample" buttons, a score ring and
  keyword chips. Nothing is uploaded anywhere, the text never leaves the page

## Run it

Python (no libraries to install, just Python 3):

```bash
python3 screener.py                                                        # the sample pairs
python3 screener.py data/sample_resume_ml.txt data/sample_job_ml.txt       # one pair
python3 screener.py my_resume.txt some_job.txt                             # your own text files
```

Output of `python3 screener.py`:

```
Resume: data/sample_resume_web.txt
Job   : data/sample_job_frontend.txt
Match score: 41.0 / 100
Job keywords found in resume: 26 of 71
Top matched keywords: css, responsive, html, javascript, react, pages, ui, components, design, flexbox, github, grid
Top missing keywords: build, developer, frontend, intern, knowledge, looking, role, accessibility, application, basic, code, designers

All sample pairs:
  sample_resume_web.txt  vs sample_job_frontend.txt   41.0
  sample_resume_web.txt  vs sample_job_ml.txt          4.1
  sample_resume_ml.txt   vs sample_job_frontend.txt    2.7
  sample_resume_ml.txt   vs sample_job_ml.txt         39.9
```

Web page (it loads React from a CDN, so it needs a local server and an
internet connection, but no build step):

```bash
python3 -m http.server 8000
# then open http://localhost:8000/
```

## How it works

1. **Tokenise**: lowercase the text, pull out the words, drop stop-words
   like "the" and "with".
2. **TF-IDF**: each word gets a weight = how often it appears in the
   document (TF) x how rare it is (IDF).
3. **Cosine similarity**: treat the two documents as vectors of weights
   and measure the angle between them. Same direction = 1, nothing in
   common = 0. The score is that number x 100.

About the IDF part, because I got stuck on it: IDF is supposed to come
from a large collection of documents, and here there are only two. With
two documents, every word is in either one or both, so IDF can only take
two values and mostly just punishes the words the documents share. So
instead the IDF is counted over a small reference corpus: the four
sample documents in `data/` plus the two texts being compared (six
documents at most). Words that show up in most of them, like "learning"
or "git", count for less. That is a real effect but a small one. Six
short documents is nowhere near enough to know which words are rare in
general, so in practice this behaves much like plain word-count cosine
similarity with stop-words removed.

The formula is `idf = ln((1 + N) / (1 + df)) + 1`, the smoothed version,
so no weight is ever zero.

`screener.py` and `scorer.js` are the same algorithm line for line. I
ran both on all four sample pairs and got the same scores (41.0, 4.1,
2.7, 39.9) and the same keyword lists in the same order.

## Limits

- It matches keywords, it does not understand anything. "Built user
  interfaces" does not match "UI", and "component" does not match
  "components", because there is no stemming or synonym handling.
- The score is not a percentage of fit. Two different texts never get
  near 100; the best sample pair scores 41.
- The "missing" list includes filler words from the job description
  ("looking", "role") next to real skills, because the tool cannot tell
  them apart.
- Repeating a keyword many times raises the score, so it is easy to game.
- This is not a real hiring tool. Used for real decisions it could be
  unfair: it would reward people who copy the wording of the job advert
  and mark down good candidates who describe the same skills differently.

## The data

Everything in `data/` is made up by me for testing. No real people,
companies or job openings.

- `sample_resume_web.txt` — "Sample Candidate A", a web-development-leaning student
- `sample_resume_ml.txt` — "Sample Candidate B", a machine-learning-leaning student
- `sample_job_frontend.txt` — a fictional "Frontend Developer Intern" role
- `sample_job_ml.txt` — a fictional "Machine Learning Intern" role
- `samples.json` — the same four texts in one file, for the web page to load

## Try next

- Add stemming so "component" and "components" count as the same word
- Treat phrases like "machine learning" or "REST API" as single keywords
- Build the IDF from a much larger set of job descriptions
- Let the page read a PDF resume instead of pasted text

## Learning

Built while learning Python, JavaScript, React and text similarity (TF-IDF) — AI student at Shah & Anchor Kutchhi Engineering College (SAKEC), Mumbai.
