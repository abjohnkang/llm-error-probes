// Question browser for the llm-error-probes website.
// Plain JavaScript, no libraries. Loads data/questions.json (made by
// scripts/export_site_data.py) and shows the 2,809 test questions with
// filters, a text search and a sort.
//
// Safety: question text comes from a dataset, so it is always inserted with
// textContent (shown as plain text), never as HTML.

const LETTERS = ["A", "B", "C", "D"];
const PAGE_SIZE = 25; // questions shown at once; "Show more" adds this many

let questions = [];   // all test questions, from the JSON file
let matches = [];     // the questions that pass the current filters, sorted
let shown = 0;        // how many of `matches` are on the page

// ---------- Small helpers ----------

// "high_school_us_history" -> "High school US history"
function subjectName(subject) {
  const words = subject.split("_").map(w => (w === "us" ? "US" : w));
  const text = words.join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// A rank (0 to 1) as plain words. 0.989 -> "riskier than 99% of test questions".
// The extremes get their own words, so we never print "riskier than 100%".
function rankText(rank) {
  if (rank >= 1) return "the riskiest of all test questions";
  if (rank <= 0) return "the least risky of all test questions";
  const pct = Math.min(99, Math.max(1, Math.round(rank * 100)));
  return `riskier than ${pct}% of test questions`;
}

// Make an element with a class and plain-text content.
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// One labeled bar: "The probe ▬▬▬▬▬▬ riskier than 99% of test questions".
function meterRow(label, rank) {
  const row = el("div", "meter-row");
  row.append(el("span", "meter-label", label));
  const meter = el("div", "meter");
  meter.setAttribute("role", "img");
  meter.setAttribute("aria-label", rankText(rank));
  const fill = el("span");
  fill.style.width = `${Math.round(rank * 100)}%`;
  meter.append(fill);
  row.append(meter, el("span", "meter-value", rankText(rank)));
  return row;
}

// ---------- One question in the list ----------

function questionCard(q) {
  const li = el("li", "q-card");

  const top = el("div", "q-top");
  top.append(el("span", "q-subject", `${subjectName(q.subject)} · ${q.category}`));
  top.append(el("span", q.correct ? "badge badge-right" : "badge badge-wrong",
                q.correct ? "Model was right" : "Model was wrong"));
  li.append(top);

  li.append(el("p", "q-text", q.question));

  const answer = q.correct
    ? `The model answered ${LETTERS[q.pick]}, the right answer.`
    : `The model answered ${LETTERS[q.pick]}. The right answer is ${LETTERS[q.answer]}.`;
  li.append(el("p", "q-answer", answer));

  const meters = el("div", "meters");
  meters.append(meterRow("The model's confidence", q.conf_rank));
  meters.append(meterRow("The probe", q.probe_rank));
  li.append(meters);

  li.append(details(q));
  return li;
}

// The full question and its four options, opened with a click.
// While it is open, the question text is no longer cut off (see style.css).
function details(q) {
  const box = el("details", "q-details");
  box.append(el("summary", "", "Show the full question and the options"));
  const choices = el("ul", "choices");
  q.choices.forEach((choice, i) => {
    const isPick = i === q.pick;
    const isAnswer = i === q.answer;
    const item = el("li", "choice" + (isAnswer ? " choice-right" : isPick ? " choice-wrong" : ""));
    item.append(el("span", "letter", LETTERS[i]), document.createTextNode(choice));
    let tag = "";
    if (isPick && isAnswer) tag = "the model's answer: right";
    else if (isPick) tag = "the model's answer: wrong";
    else if (isAnswer) tag = "the right answer";
    if (tag) item.append(el("span", "tag", tag));
    choices.append(item);
  });
  box.append(choices);
  box.append(el("p", "muted small", `MMLU test question ${q.qid}, subject: ${subjectName(q.subject)}.`));
  return box;
}

// ---------- Where the probe and confidence disagree most ----------
// The 4 groups are chosen in scripts/export_site_data.py, by one rule:
// the biggest gap between the probe's rank and confidence's rank.

function showGroups(groups, byQid) {
  for (const list of document.querySelectorAll("[data-group]")) {
    const qids = groups[list.dataset.group] || [];
    list.replaceChildren(...qids.map(qid => questionCard(byQid.get(qid))));
  }
}

// ---------- Filters, search and sort ----------

const form = document.getElementById("browser-controls");
const categorySelect = document.getElementById("f-category");
const subjectSelect = document.getElementById("f-subject");
const resultSelect = document.getElementById("f-result");
const searchInput = document.getElementById("f-search");
const sortSelect = document.getElementById("f-sort");
const list = document.getElementById("q-list");
const status = document.getElementById("q-status");
const moreButton = document.getElementById("q-more");

// Fill the subject menu with the subjects of the chosen category.
function fillSubjects() {
  const category = categorySelect.value;
  const subjects = [...new Set(
    questions.filter(q => !category || q.category === category).map(q => q.subject)
  )].sort();
  const previous = subjectSelect.value;
  subjectSelect.replaceChildren(new Option("All subjects", ""));
  for (const s of subjects) subjectSelect.append(new Option(subjectName(s), s));
  subjectSelect.value = subjects.includes(previous) ? previous : "";
}

// A fixed scramble of a question id (the "fmix32" step of MurmurHash3).
// Sorting by it gives a mixed order that looks random but is the same for
// every visitor, so the default view shows typical questions, not the
// probe's most confident picks.
function scramble(qid) {
  let h = (qid + 0x9e3779b9) >>> 0;
  h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

// Each sort returns a number for one question; higher comes first.
// Ties are broken by question id, so the order is always the same.
const SORTS = {
  "mixed": q => scramble(q.qid),
  "probe-high": q => q.probe_rank,
  "probe-low": q => -q.probe_rank,
  "conf-high": q => q.conf_rank,
  "conf-low": q => -q.conf_rank,
};

function applyFilters() {
  const category = categorySelect.value;
  const subject = subjectSelect.value;
  const result = resultSelect.value;
  const words = searchInput.value.trim().toLowerCase();
  const key = SORTS[sortSelect.value];

  matches = questions.filter(q =>
    (!category || q.category === category) &&
    (!subject || q.subject === subject) &&
    (!result || (result === "right") === q.correct) &&
    (!words || (q.question + " " + q.choices.join(" ")).toLowerCase().includes(words))
  );
  matches.sort((a, b) => key(b) - key(a) || a.qid - b.qid);

  list.replaceChildren();
  shown = 0;
  showMore();
}

function showMore() {
  const next = matches.slice(shown, shown + PAGE_SIZE);
  for (const q of next) list.append(questionCard(q));
  shown += next.length;
  const n = x => x.toLocaleString("en-US"); // 2809 -> "2,809"
  if (matches.length === 0) {
    status.textContent = "No questions match these filters.";
  } else if (matches.length === questions.length) {
    status.textContent = `Showing ${n(shown)} of all ${n(questions.length)} questions.`;
  } else {
    status.textContent = `Showing ${n(shown)} of ${n(matches.length)} matching questions (out of ${n(questions.length)}).`;
  }
  moreButton.hidden = shown >= matches.length;
}

// ---------- Start ----------

fetch("data/questions.json")
  .then(response => {
    if (!response.ok) throw new Error(response.status);
    return response.json();
  })
  .then(data => {
    questions = data.questions;
    showGroups(data.groups, new Map(questions.map(q => [q.qid, q])));
    fillSubjects();
    applyFilters();
    form.hidden = false;
  })
  .catch(() => {
    status.textContent = "The questions could not be loaded. Try reloading the page.";
  });

categorySelect.addEventListener("change", () => { fillSubjects(); applyFilters(); });
subjectSelect.addEventListener("change", applyFilters);
resultSelect.addEventListener("change", applyFilters);
sortSelect.addEventListener("change", applyFilters);
let searchTimer;
searchInput.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(applyFilters, 200); // wait until typing pauses
});
form.addEventListener("submit", event => event.preventDefault());
moreButton.addEventListener("click", showMore);
