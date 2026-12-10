import React, { useState, useEffect, useMemo, useRef } from "https://esm.sh/react@18.3.1";
import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
import htm from "https://esm.sh/htm@3.1.1";
import { score, tokenize } from "./scorer.js";

const html = htm.bind(React.createElement);

const MAX_CHIPS = 18; // keywords shown per list

// Plain-words reading of the number. Two different texts never get
// close to 100, so the bands are low on purpose.
function verdict(value) {
  if (value >= 35) return "Strong keyword overlap";
  if (value >= 20) return "Some keyword overlap";
  if (value >= 8) return "Little keyword overlap";
  return "Almost no keyword overlap";
}

function ringColour(value) {
  if (value >= 35) return "#3fb950";
  if (value >= 20) return "#58a6ff";
  if (value >= 8) return "#d29922";
  return "#f85149";
}

function ScoreRing({ value }) {
  const radius = 68;
  const around = 2 * Math.PI * radius;
  const offset = around * (1 - Math.min(value, 100) / 100);
  return html`
    <svg class="ring" viewBox="0 0 170 170" role="img"
         aria-label=${`Match score ${value.toFixed(1)} out of 100`}>
      <circle class="track" cx="85" cy="85" r=${radius} />
      <circle class="value" cx="85" cy="85" r=${radius}
              stroke=${ringColour(value)}
              stroke-dasharray=${around} stroke-dashoffset=${offset} />
      <text class="big" x="85" y="88" text-anchor="middle">${value.toFixed(1)}</text>
      <text class="small" x="85" y="108" text-anchor="middle">out of 100</text>
    </svg>`;
}

function Chips({ items, kind, empty }) {
  if (!items.length) return html`<p class="none">${empty}</p>`;
  const shown = items.slice(0, MAX_CHIPS);
  return html`
    <ul class="chips">
      ${shown.map((item) => html`<li key=${item.term} class=${`chip ${kind}`}>${item.term}</li>`)}
    </ul>
    ${items.length > shown.length &&
      html`<p class="hint">Showing the top ${shown.length} of ${items.length}.</p>`}`;
}

function TextField({ id, label, value, onChange, samples, samplesState, placeholder }) {
  const words = useMemo(() => tokenize(value).length, [value]);
  return html`
    <div class="card">
      <div class="field-head">
        <label for=${id}>${label}</label>
        <div class="samples">
          <span>${samplesState === "loading" ? "Loading samples…" : "Load sample:"}</span>
          ${samples.map((sample) => html`
            <button key=${sample.id} type="button" onClick=${() => onChange(sample.text)}>
              ${sample.label}
            </button>`)}
        </div>
      </div>
      <textarea id=${id} value=${value} placeholder=${placeholder} spellcheck="false"
                onInput=${(event) => onChange(event.target.value)}></textarea>
      <p class="count">${words} keyword${words === 1 ? "" : "s"} after removing common words</p>
    </div>`;
}

function Result({ result }) {
  if (!result) {
    return html`
      <div class="card result empty">
        Paste a resume and a job description (or load the samples), then press
        "Score match". The result shows up here.
      </div>`;
  }
  const found = result.matched.length;
  const share = result.jobTerms ? (100 * found) / result.jobTerms : 0;
  return html`
    <div class="card result" id="result">
      <div class="score-box">
        <${ScoreRing} value=${result.score} />
        <p class="verdict">${verdict(result.score)}</p>
        <p class="stat">${found} of ${result.jobTerms} job keywords found in the resume</p>
        <div class="bar" aria-hidden="true"><div style=${{ width: `${share}%` }}></div></div>
      </div>
      <div class="keywords">
        <section>
          <h2>Matched keywords <span>(${found})</span></h2>
          <${Chips} items=${result.matched} kind="hit"
                    empty="No keywords in common." />
        </section>
        <section>
          <h2>Missing from the resume <span>(${result.missing.length})</span></h2>
          <${Chips} items=${result.missing} kind="miss"
                    empty="Every job keyword appears in the resume." />
        </section>
      </div>
    </div>`;
}

function App() {
  const [resume, setResume] = useState("");
  const [job, setJob] = useState("");
  const [samples, setSamples] = useState({ resumes: [], jobs: [] });
  const [samplesState, setSamplesState] = useState("loading"); // loading | ready | error
  const [result, setResult] = useState(null);
  const [message, setMessage] = useState("");
  const resultRef = useRef(null);

  // The sample texts are also the small reference corpus for IDF.
  useEffect(() => {
    fetch("./data/samples.json")
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((data) => {
        setSamples({ resumes: data.resumes, jobs: data.jobs });
        setSamplesState("ready");
      })
      .catch(() => setSamplesState("error"));
  }, []);

  const corpus = useMemo(
    () => [...samples.resumes, ...samples.jobs].map((sample) => sample.text),
    [samples]
  );

  // Editing either text makes the old result stale, so hide it.
  const edit = (setter) => (text) => {
    setter(text);
    setResult(null);
    setMessage("");
  };

  function run() {
    if (!tokenize(resume).length || !tokenize(job).length) {
      setResult(null);
      setMessage("Add some text to both boxes first.");
      return;
    }
    setMessage("");
    setResult(score(resume, job, corpus));
    // Wait for the panel to render, then bring it into view on phones.
    setTimeout(() => {
      if (resultRef.current && window.innerWidth < 760) {
        resultRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }, 50);
  }

  function clear() {
    setResume("");
    setJob("");
    setResult(null);
    setMessage("");
  }

  return html`
    <div class="page">
      <header>
        <h1>Resume Screener</h1>
        <p>Scores how well a resume matches a job description using TF-IDF and
           cosine similarity, and lists the job keywords the resume has and
           does not have.</p>
      </header>

      <div class="privacy">
        <span class="dot" aria-hidden="true"></span>
        <span>Everything runs in your browser. The text you paste is not
          uploaded, sent or saved anywhere.</span>
      </div>

      <div class="inputs">
        <${TextField} id="resume" label="Resume" value=${resume}
          onChange=${edit(setResume)} samples=${samples.resumes}
          samplesState=${samplesState} placeholder="Paste the resume text here" />
        <${TextField} id="job" label="Job description" value=${job}
          onChange=${edit(setJob)} samples=${samples.jobs}
          samplesState=${samplesState} placeholder="Paste the job description here" />
      </div>

      <div class="actions">
        <button class="primary" type="button" id="score" onClick=${run}>Score match</button>
        <button class="ghost" type="button" onClick=${clear}
                disabled=${!resume && !job}>Clear</button>
        ${message && html`<span class="message" role="status">${message}</span>`}
        ${samplesState === "error" && html`<span class="message error" role="status">
          The sample texts could not be loaded. You can still paste your own text.</span>`}
      </div>

      <div ref=${resultRef}><${Result} result=${result} /></div>

      <footer>
        <p>This is a learning project. It counts overlapping keywords and does
           not understand what a resume says, so it should not be used to
           make real hiring decisions.</p>
        <p>The sample resumes and job descriptions are made up.
           Code: <a href="https://github.com/akshatgade28/resume-screener">github.com/akshatgade28/resume-screener</a></p>
      </footer>
    </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
