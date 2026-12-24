import * as pdfjsLib from "/web/vendor/pdfjs/pdf.min.mjs";

// The viewer components read the library from the global rather than importing it.
globalThis.pdfjsLib = pdfjsLib;
const { EventBus, LinkTarget, PDFLinkService, PDFViewer } = await import(
  "/web/vendor/pdfjs/pdf_viewer.mjs"
);

const VENDOR = "/web/vendor/pdfjs";
pdfjsLib.GlobalWorkerOptions.workerSrc = `${VENDOR}/pdf.worker.min.mjs`;

const $ = (id) => document.getElementById(id);
const headers = { "x-sypy-token": location.hash.slice(1) };

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

async function api(path, body) {
  const response = await fetch(`/api/${path}`, {
    headers,
    ...(body && { method: "POST", body: JSON.stringify(body) }),
  });
  if (!response.ok) {
    const said = await response.json().catch(() => ({}));
    throw new Error(said.error || `the server answered ${response.status}`);
  }
  return response;
}

// ---- the document ----------------------------------------------------------

const eventBus = new EventBus();
const linkService = new PDFLinkService({ eventBus, externalLinkTarget: LinkTarget.BLANK });
const viewer = new PDFViewer({ container: $("scroller"), viewer: $("viewer"), eventBus, linkService });
linkService.setViewer(viewer);

eventBus.on("pagesinit", () => { viewer.currentScaleValue = "page-width"; });
eventBus.on("pagechanging", ({ pageNumber }) => { $("page").value = pageNumber; });

async function openDocument() {
  const pdf = await pdfjsLib.getDocument({
    url: "/api/pdf",
    httpHeaders: headers,
    cMapUrl: `${VENDOR}/cmaps/`,
    cMapPacked: true,
    standardFontDataUrl: `${VENDOR}/standard_fonts/`,
    wasmUrl: `${VENDOR}/wasm/`,
    iccUrl: `${VENDOR}/iccs/`,
  }).promise;
  viewer.setDocument(pdf);
  linkService.setDocument(pdf);
  $("pages").textContent = pdf.numPages;
  $("page").max = pdf.numPages;
}

function goTo(page) {
  if (page >= 1 && page <= viewer.pagesCount) viewer.currentPageNumber = page;
}
$("page").addEventListener("change", () => goTo($("page").valueAsNumber));
$("zoom-in").addEventListener("click", () => viewer.increaseScale());
$("zoom-out").addEventListener("click", () => viewer.decreaseScale());
$("zoom-fit").addEventListener("click", () => { viewer.currentScaleValue = "page-width"; });
new ResizeObserver(() => {
  if (viewer.currentScaleValue === "page-width") viewer.currentScaleValue = "page-width";
}).observe($("scroller"));

// ---- the passage -----------------------------------------------------------

let passage = null; // { first, last, quote }

const label = ({ first, last }) => (first === last ? `p. ${first}` : `pp. ${first}-${last}`);

function setPassage(next, range) {
  passage = next;
  $("passage").hidden = !next;
  if (next) {
    $("passage-page").textContent = label(next);
    $("passage-text").textContent = next.quote;
  }
  // The browser drops the selection once the question box has focus. This keeps
  // the passage marked in the document for as long as it is the one asked about.
  if (globalThis.Highlight) {
    CSS.highlights.delete("passage");
    if (range) CSS.highlights.set("passage", new Highlight(range));
  }
}

function pageOf(node) {
  const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  const page = element?.closest(".page");
  return page && $("viewer").contains(page) ? Number(page.dataset.pageNumber) : null;
}

function takeSelection() {
  const selection = getSelection();
  if (!selection.rangeCount || selection.isCollapsed) return;
  const range = selection.getRangeAt(0);
  const quote = selection.toString().replace(/\s+/g, " ").trim();
  const start = pageOf(range.startContainer);
  const end = pageOf(range.endContainer);
  if (!quote || !(start || end)) return;
  // A drag that ends in the margin lands outside any page.
  setPassage({ first: start ?? end, last: end ?? start, quote }, range.cloneRange());
}
document.addEventListener("pointerup", () => setTimeout(takeSelection));
$("scroller").addEventListener("keyup", takeSelection);
$("passage-clear").addEventListener("click", () => setPassage(null));
$("passage-page").addEventListener("click", () => goTo(passage.first));

// ---- the history -----------------------------------------------------------

marked.use(markedKatex({ throwOnError: false, nonStandard: true }));

function render(markdown) {
  const box = document.createElement("div");
  box.innerHTML = DOMPurify.sanitize(marked.parse(markdown), {
    FORBID_TAGS: ["style", "form", "input", "button", "img", "audio", "video"],
    FORBID_ATTR: ["id"],
  });
  for (const link of box.querySelectorAll("a[href]")) {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  linkPages(box);
  return box;
}

// "[p. 4]" in an answer, and "p. 4" at the head of an entry, go to the page.
function linkPages(box) {
  const texts = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
  const found = [];
  while (texts.nextNode()) {
    if (!texts.currentNode.parentElement.closest("a, code, .katex")) found.push(texts.currentNode);
  }
  for (const node of found) {
    const pattern = node.parentElement.closest("h2") ? /pp?\. ?\d+(?:-\d+)?/g : /\[pp?\. ?\d+[^\]]*\]/g;
    let from = 0;
    const pieces = [];
    for (const match of node.data.matchAll(pattern)) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "page-link";
      button.textContent = match[0];
      button.addEventListener("click", () => goTo(Number(match[0].match(/\d+/)[0])));
      pieces.push(node.data.slice(from, match.index), button);
      from = match.index + match[0].length;
    }
    if (pieces.length) node.replaceWith(...pieces, node.data.slice(from));
  }
}

function show(markdown) {
  $("log").replaceChildren(render(markdown));
  $("empty").hidden = Boolean(markdown);
}

function toBottom() {
  $("history").scrollTop = $("history").scrollHeight;
}

let current = ""; // this session, as markdown

async function loadState() {
  const state = await (await api("state")).json();
  document.title = state.title;
  $("title").textContent = state.title;
  $("agent").textContent = state.agent;
  current = state.history;
  show(current);
  toBottom();
  for (const name of state.earlier) {
    const option = new Option(name.replace(/^reading-|\.md$/g, ""), name);
    $("sessions").add(option);
  }
  if (state.busy) waitForAnswer();
}

// The page was reloaded while an answer was being written. It goes on without
// us and is in the history when it is done.
function waitForAnswer() {
  setBusy(true);
  const timer = setInterval(async () => {
    try {
      const state = await (await api("state")).json();
      if (state.busy) return;
      current = state.history;
      if (!$("sessions").value) show(current);
      toBottom();
    } catch (error) {
      showError(error.message);
    }
    clearInterval(timer);
    setBusy(false);
  }, 1000);
}

$("sessions").addEventListener("change", async () => {
  const name = $("sessions").value;
  showError("");
  try {
    const text = name ? (await (await api(`earlier/${name}`)).json()).history : current;
    if ($("sessions").value === name) show(text);
  } catch (error) {
    showError(error.message);
  }
});

// ---- asking ----------------------------------------------------------------

let busy = false;

function setBusy(next) {
  busy = next;
  $("ask").disabled = next;
  $("ask").textContent = next ? "Answering…" : "Ask";
  $("stop").hidden = !next;
}

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

async function ask() {
  const question = $("question").value.trim();
  if (!question || busy) return;
  const page = viewer.currentPageNumber;
  const about = passage ?? { first: page, last: page, quote: "" };

  showError("");
  setBusy(true);
  $("sessions").value = "";
  show(current);
  $("empty").hidden = true;

  const pending = document.createElement("div");
  const heading = document.createElement("h2");
  heading.textContent = label(about);
  const asked = document.createElement("p");
  asked.textContent = question;
  const answer = document.createElement("div");
  answer.textContent = "…";
  pending.append(heading, asked, answer);
  $("log").append(pending);
  toBottom();

  let text = "";
  let drawing = 0;
  let answered = false;
  try {
    const response = await api("ask", { ...about, question });
    for await (const event of events(response)) {
      if (event.type === "text") {
        text += event.text;
        drawing ||= requestAnimationFrame(() => {
          drawing = 0;
          const box = $("history");
          const following = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
          answer.replaceChildren(render(text));
          if (following) toBottom();
        });
      } else if (event.type === "answer") {
        answered = true;
        current += event.entry;
        cancelAnimationFrame(drawing);
        pending.replaceChildren(render(event.entry));
        $("question").value = "";
        setPassage(null);
      } else if (event.type === "error") {
        showError(event.message);
      }
    }
  } catch (error) {
    showError(error.message);
  }
  cancelAnimationFrame(drawing);
  // Stopped or failed: nothing was kept, and the question is still in the box.
  if (!answered) pending.remove();
  $("empty").hidden = Boolean(current);
  setBusy(false);
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    ask();
  }
});
$("stop").addEventListener("click", () => api("stop", {}).catch((error) => showError(error.message)));

// Held open for as long as the page is, so that a reader started from the picker
// can tell when to quit.
api("presence").then((response) => response.text()).catch(() => {});

loadState().catch((error) => showError(error.message));
openDocument().catch((error) => showError(`Could not open the document: ${error.message}`));
