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

// What the server last took down, which is what an agent will be given. The
// footer shows that and not merely what was dragged over.
function showPassage(selection) {
  $("passage").hidden = !selection;
  $("empty").hidden = Boolean(selection);
  if (!selection) return;
  $("passage-page").textContent = selection.label;
  $("passage-page").onclick = () => goTo(selection.first);
  $("passage-text").textContent = selection.quote;
  $("passage-text").title = selection.quote;
}

// The browser drops its own selection on the next click. This keeps the passage
// marked in the document for as long as it is the current one.
function mark(range) {
  if (!globalThis.Highlight) return;
  CSS.highlights.delete("passage");
  if (range) CSS.highlights.set("passage", new Highlight(range));
}

function pageOf(node) {
  const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  const page = element?.closest(".page");
  return page && $("viewer").contains(page) ? Number(page.dataset.pageNumber) : null;
}

let sent = ""; // the last selection sent, so a stray click does not send it again

async function send(body, range) {
  const key = JSON.stringify(body);
  if (key === sent) return;
  sent = key;
  try {
    const { selection } = await (await api("selection", body)).json();
    if (sent !== key) return; // something else was selected meanwhile
    showError("");
    showPassage(selection);
    mark(selection && range);
  } catch (error) {
    sent = "";
    showPassage(null);
    $("empty").hidden = true;
    mark(null);
    showError(`Your agent cannot see this selection: ${error.message}`);
  }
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
  send({ first: start ?? end, last: end ?? start, quote }, range.cloneRange());
}
document.addEventListener("pointerup", () => setTimeout(takeSelection));
$("scroller").addEventListener("keyup", takeSelection);
$("passage-clear").addEventListener("click", () => {
  getSelection().removeAllRanges();
  send({ quote: "" });
});

// ---- starting --------------------------------------------------------------

async function loadState() {
  const state = await (await api("state")).json();
  document.title = state.title;
  $("title").textContent = state.title;
  showPassage(state.selection);
}

// Held open for as long as the page is, so that the server can tell when to quit.
api("presence").then((response) => response.text()).catch(() => {});

loadState().catch((error) => showError(error.message));
openDocument().catch((error) => showError(`Could not open the document: ${error.message}`));
