import * as pdfjsLib from "/web/vendor/pdfjs/pdf.min.mjs";

// The viewer components read the library from the global rather than importing it.
globalThis.pdfjsLib = pdfjsLib;
const { EventBus, LinkTarget, PDFFindController, PDFLinkService, PDFViewer } = await import(
  "/web/vendor/pdfjs/pdf_viewer.mjs"
);

const VENDOR = "/web/vendor/pdfjs";
pdfjsLib.GlobalWorkerOptions.workerSrc = `${VENDOR}/pdf.worker.min.mjs`;

const $ = (id) => document.getElementById(id);
// In the library this is a frame, which slides in over the list, and the list
// is what knows the token. On its own the token is in the address.
const library = location.pathname.startsWith("/read/") ? parent.library : null;
if (location.pathname.startsWith("/read/") && !library) {
  location.replace(`/#paper=${location.pathname.slice("/read/".length)}`);
}
const base = library ? `/api/paper/${location.pathname.slice("/read/".length)}` : "/api";
const headers = { "x-sypy-token": library ? library.token() : location.hash.slice(1) };
if (library) {
  $("back").hidden = $("info").hidden = $("tabs").hidden = false;
  $("title").hidden = true;
  window.drawTabs = drawTabs; // called by the library, when they change
  drawTabs();
  $("back").addEventListener("click", () => library.back());
  $("info").addEventListener("click", () => library.toggleInfo());
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") library.back();
    if (event.key === "i" && event.target.tagName !== "INPUT") library.toggleInfo();
  });
}

function drawTabs() {
  const tabs = library.tabs();
  const svg = (path) => `<svg viewBox="0 0 24 24"><path d="${path}"/></svg>`;
  const button = (className, label, act) => {
    const made = Object.assign(document.createElement("button"), { type: "button", className, ariaLabel: label, title: label });
    made.addEventListener("click", act);
    return made;
  };
  const add = button("round", "Add a document to this page", () => library.add());
  add.id = "add-tab";
  add.innerHTML = svg("M12 6v12M6 12h12");
  $("tabs").replaceChildren(
    ...tabs.map(({ id, title, front }) => {
      const tab = document.createElement("div");
      tab.className = `tab${front ? " front" : ""}`;
      const name = button("name", title, () => library.turnTo(id));
      name.textContent = title;
      if (front) name.ariaCurrent = "page";
      tab.append(name);
      if (tabs.length > 1) {
        const shut = button("shut round", `Close ${title}`, () => library.close(id));
        shut.innerHTML = svg("M7 7l10 10M17 7L7 17");
        tab.append(shut);
      }
      return tab;
    }),
    add,
  );
  $("tabs").querySelector(".front")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

async function api(path, body) {
  const response = await fetch(`${base}/${path}`, {
    headers,
    ...(body && { method: "POST", body: JSON.stringify(body) }),
  });
  if (!response.ok) {
    const said = await response.json().catch(() => ({}));
    throw new Error(said.error || `the server answered ${response.status}`);
  }
  return response;
}

// The browser is started on an address that works once. Trade it for the token,
// and leave that in the address so the page can be reloaded.
if (!library && location.hash.startsWith("#once=")) {
  headers["x-sypy-token"] = location.hash.slice("#once=".length);
  try {
    const { token } = await (await api("enter", {})).json();
    headers["x-sypy-token"] = token;
    history.replaceState(null, "", `#${token}`);
  } catch (error) {
    showError(error.message);
  }
}

// ---- the document ----------------------------------------------------------

const eventBus = new EventBus();
const linkService = new PDFLinkService({ eventBus, externalLinkTarget: LinkTarget.BLANK });
const findController = new PDFFindController({ eventBus, linkService });
const viewer = new PDFViewer({ container: $("scroller"), viewer: $("viewer"), eventBus, linkService, findController });
linkService.setViewer(viewer);

// The header lies over the pages, so what is gone to has to stop short of it.
// Not when pdf.js puts back the place it was at, as it does after a zoom.
const besideHeader = () => { $("scroller").scrollTop -= document.querySelector("header").offsetHeight; };
const scrollTo = viewer.scrollPageIntoView.bind(viewer);
viewer.scrollPageIntoView = (where) => {
  scrollTo(where);
  if (!where.allowNegativeOffset) besideHeader();
};
const scrollToMatch = findController.scrollMatchIntoView.bind(findController);
findController.scrollMatchIntoView = (match) => {
  const before = $("scroller").scrollTop;
  scrollToMatch(match); // which leaves it alone when it is not one just gone to
  if ($("scroller").scrollTop !== before) besideHeader();
};

eventBus.on("pagesinit", () => { viewer.currentScaleValue = "page-width"; });
eventBus.on("pagechanging", ({ pageNumber }) => { $("page").value = pageNumber; });

async function openDocument() {
  const pdf = await pdfjsLib.getDocument({
    url: `${base}/pdf`,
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
  drawBookmarks(pdf).catch((error) => { $("bookmarks").textContent = `The bookmarks could not be read: ${error.message}`; });
}

function goTo(page) {
  if (!(page >= 1 && page <= viewer.pagesCount)) return;
  viewer.currentPageNumber = page;
  besideHeader();
}
$("page").addEventListener("change", () => goTo($("page").valueAsNumber));
$("zoom-in").addEventListener("click", () => viewer.increaseScale());
$("zoom-out").addEventListener("click", () => viewer.decreaseScale());
$("zoom-fit").addEventListener("click", () => { viewer.currentScaleValue = "page-width"; });
new ResizeObserver(() => {
  if (viewer.currentScaleValue === "page-width") viewer.currentScaleValue = "page-width";
}).observe($("scroller"));

// ---- as a textbook ---------------------------------------------------------
//
// Its bookmarks down the side, and a search. An agent is told of the document,
// its bookmarks and the page it is at for as long as this is on, whether or not
// anything is selected. On a narrow screen the contents lie over the page, and
// are put away when they have been used, with the document still a textbook.

const remembered = `sypy-book ${library ? location.pathname : ""}`;
let asBook = false;

function setBook(on) {
  asBook = on;
  document.body.classList.toggle("book", on);
  $("book").ariaPressed = String(on);
  showContents(on);
  if (library) on ? localStorage.setItem(remembered, "1") : localStorage.removeItem(remembered);
  if (on) return tellPage();
  clearTimeout(telling);
  find("");
  $("find-words").value = "";
  inTurn(() => api("book", { page: null }).catch(() => {}));
}

function showContents(on) {
  document.body.classList.toggle("contents", on);
  $("contents").inert = !on;
}

const narrow = matchMedia("(max-width: 899px)");
$("book").addEventListener("click", () => {
  // Put away on a narrow screen, they are what is wanted, and not the end of it.
  if (asBook && narrow.matches && !document.body.classList.contains("contents")) showContents(true);
  else setBook(!asBook);
});
const putAway = () => { if (narrow.matches) showContents(false); };
$("scroller").addEventListener("pointerdown", putAway);

const others = () => library?.tabs().filter((tab) => !tab.front).map((tab) => tab.id);

let telling;
function tellPage() {
  clearTimeout(telling);
  telling = setTimeout(() => {
    // One in a tab behind is not what is being read.
    if (!asBook || !viewer.pagesCount || (library && !library.isFront(base.split("/").at(-1)))) return;
    inTurn(() => api("book", { page: viewer.currentPageNumber, beside: others() }).catch(() => {}));
  }, 600);
}
eventBus.on("pagechanging", tellPage);
window.addEventListener("focus", tellPage); // also when its tab comes to the front

let marks = []; // { page, row, twist, below, above }, in the order they come

async function drawBookmarks(pdf) {
  const icon = '<svg viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>';
  const make = (tag, props, ...children) => {
    const made = Object.assign(document.createElement(tag), props);
    made.append(...children);
    return made;
  };
  const draw = (items, above) =>
    items.flatMap((item) => {
      const twist = make("button", { type: "button", className: `twist${item.items.length ? "" : " leaf"}`, ariaLabel: `Show what is in ${item.title}`, ariaExpanded: "false", innerHTML: icon });
      const number = make("span", {});
      const to = make("button", { type: "button", className: "to" }, make("span", {}, item.title), number);
      const row = make("div", { className: "mark" }, twist, to);
      const below = make("div", { className: "below", hidden: true });
      const mark = { page: null, dest: item.dest, number, row, twist, below, above };
      marks.push(mark);
      below.append(...draw(item.items, mark));
      twist.addEventListener("click", () => unfold(mark, below.hidden));
      to.addEventListener("click", async () => {
        if (!item.dest) { unfold(mark, below.hidden); return; }
        await linkService.goToDestination(item.dest);
        showAt(mark); // though others may start on the same page
        putAway();
      });
      return [row, below];
    });
  const outline = (await pdf.getOutline()) ?? [];
  marks = [];
  $("bookmarks").replaceChildren(...draw(outline, null));
  if (!outline.length) {
    $("bookmarks").replaceChildren(make("p", {}, "This PDF has no bookmarks. You and your agent can still search in it."));
    return;
  }
  if (outline.length === 1) unfold(marks[0], true); // all of it is in the one
  await Promise.all(marks.map(async (mark) => {
    try {
      const dest = typeof mark.dest === "string" ? await pdf.getDestination(mark.dest) : mark.dest;
      if (!dest) return;
      mark.page = (Number.isInteger(dest[0]) ? dest[0] : await pdf.getPageIndex(dest[0])) + 1;
      mark.number.textContent = mark.page;
    } catch { /* one that leads nowhere */ }
  }));
  showSection();
}

function unfold(mark, open) {
  mark.below.hidden = !open;
  mark.twist.ariaExpanded = String(open);
}

let at = null;
function showAt(mark) {
  if (mark === at) return;
  at?.row.classList.remove("at");
  at = mark;
  if (!mark) return;
  mark.row.classList.add("at");
  for (let above = mark.above; above; above = above.above) unfold(above, true);
  const { top, bottom } = mark.row.getBoundingClientRect();
  const box = $("bookmarks").getBoundingClientRect();
  if (top < box.top || bottom > box.bottom) $("bookmarks").scrollTop += top - box.top - box.height / 3;
}

function showSection() {
  const page = viewer.currentPageNumber;
  if (at?.page === page) return;
  showAt(marks.findLast((mark) => mark.page !== null && mark.page <= page) ?? null);
}
eventBus.on("pagechanging", showSection);

function find(query, { again = false, back = false } = {}) {
  eventBus.dispatch("find", {
    source: window, type: again ? "again" : "", query, findPrevious: back,
    caseSensitive: false, entireWord: false, highlightAll: true, matchDiacritics: false,
  });
  if (query) return;
  $("find-count").textContent = "";
  $("find-back").disabled = $("find-on").disabled = true;
}
function showCount({ matchesCount: { current: which, total } }) {
  if (!$("find-words").value) return;
  $("find-count").textContent = total ? `${which} of ${total}` : "none";
  $("find-back").disabled = $("find-on").disabled = !total;
}
eventBus.on("updatefindmatchescount", showCount);
eventBus.on("updatefindcontrolstate", showCount);
eventBus.on("updatetextlayermatches", () => setTimeout(drawMark)); // which builds the text again
const step = (back) => find($("find-words").value, { again: true, back });
let typing;
$("find-words").addEventListener("input", () => {
  clearTimeout(typing);
  typing = setTimeout(() => find($("find-words").value.trim()), 250);
});
$("find-on").addEventListener("click", () => step(false));
$("find-back").addEventListener("click", () => step(true));
$("find-words").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.target.value) step(event.shiftKey);
  if (event.key !== "Escape") return;
  event.stopPropagation(); // out of the search, and not out of the document
  event.target.value = "";
  find("");
  $("scroller").focus();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "b" && !event.ctrlKey && !event.metaKey && !event.altKey && event.target.tagName !== "INPUT") $("book").click();
  // The browser's own finds only the few pages that are drawn.
  if (asBook && event.key === "f" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    showContents(true);
    $("find-words").select();
  }
});

// ---- the passage -----------------------------------------------------------

let current = null; // the id of the passage shown, which is what × clears

// What the server last took down, which is what an agent will be given. The
// footer shows that and not merely what was dragged over.
function showPassage(selection) {
  if (selection?.id !== current) mark([]);
  current = selection?.id ?? null;
  $("passage").hidden = !selection;
  $("empty").hidden = Boolean(selection);
  if (!selection) return;
  const beside = selection.beside.length;
  $("passage-beside").textContent = beside ? `with ${beside} open paper${beside === 1 ? "" : "s"}` : "";
  $("passage-beside").title = selection.beside.join("\n");
  $("passage-page").textContent = selection.label;
  $("passage-page").onclick = () => goTo(selection.first);
  $("passage-text").textContent = selection.quote;
  $("passage-text").title = selection.quote;
}

// The browser drops its own selection on the next click. The mark keeps the
// passage highlighted for as long as it is the current one. It is held as
// offsets into each page's text and not as a range, because pdf.js throws away
// the text of pages scrolled far enough off, and builds it again on return.
let marked = []; // { page, from, to }

function mark(parts) {
  marked = parts;
  drawMark();
}

const textLayer = (page) => $("viewer").querySelector(`.page[data-page-number="${page}"] .textLayer`);

function drawMark() {
  if (!globalThis.Highlight) return;
  const ranges = marked.map(rangeOf).filter(Boolean);
  CSS.highlights.delete("passage");
  if (ranges.length) CSS.highlights.set("passage", new Highlight(...ranges));
}
eventBus.on("textlayerrendered", drawMark);

function rangeOf({ page, from, to }) {
  const layer = textLayer(page);
  if (!layer) return null;
  const range = document.createRange();
  const texts = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
  let before = 0;
  let started = false;
  while (texts.nextNode()) {
    const node = texts.currentNode;
    const after = before + node.length;
    if (!started && after > from) {
      range.setStart(node, from - before);
      started = true;
    }
    if (started) range.setEnd(node, Math.min(node.length, to - before));
    if (after >= to) break;
    before = after;
  }
  return started ? range : null;
}

function partsOf(range, first, last) {
  const parts = [];
  for (let page = first; page <= last; page++) {
    const layer = textLayer(page);
    if (!layer) continue;
    const upTo = (node, offset) => {
      const lead = document.createRange();
      lead.selectNodeContents(layer);
      lead.setEnd(node, offset);
      return lead.toString().length;
    };
    parts.push({
      page,
      from: layer.contains(range.startContainer) ? upTo(range.startContainer, range.startOffset) : 0,
      to: layer.contains(range.endContainer) ? upTo(range.endContainer, range.endOffset) : Infinity,
    });
  }
  return parts;
}

// One request at a time, so that the server takes selections down in the order
// they were made, and an old answer never replaces a newer one on the page.
let last = Promise.resolve();
const inTurn = (work) => (last = last.then(work, work));

const send = (body, parts) =>
  inTurn(async () => {
    try {
      const { selection } = await (await api("selection", body)).json();
      showError("");
      showPassage(selection);
      if (parts) mark(parts);
    } catch (error) {
      showPassage(null);
      $("empty").hidden = true;
      showError(`Your agent cannot see this selection: ${error.message}`);
    }
  });

function pageOf(node) {
  const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  const page = element?.closest(".page");
  return page && $("viewer").contains(page) ? Number(page.dataset.pageNumber) : null;
}

// Set by the browser's own event and not by comparing passages: selecting the
// same words again is a selection, and another reader may have made one between.
let changed = false;
let overPage = true;
let pressed = false;
let touch = false; // a finger, which selects with the handles the browser draws
let settling;
let good = null; // the selection as it was when the pointer was last on a page

document.addEventListener("pointermove", (event) => { overPage = pageOf(event.target) !== null; });
document.addEventListener("pointerdown", (event) => {
  overPage = pageOf(event.target) !== null;
  touch = event.pointerType === "touch";
  pressed = !touch;
  good = null;
});
document.addEventListener("pointercancel", () => { pressed = false; });
document.addEventListener("selectionchange", () => {
  changed = true;
  const range = selectedRange();
  if (range && overPage) good = range.cloneRange();
  if (!touch) return;
  // Nothing is said when a handle is let go of, so wait for it to stay put.
  clearTimeout(settling);
  settling = setTimeout(() => takeSelection(false), 600);
});

function selectedRange() {
  const selection = getSelection();
  if (!selection.rangeCount || selection.isCollapsed) return null;
  const range = selection.getRangeAt(0);
  return pageOf(range.startContainer) && pageOf(range.endContainer) ? range : null;
}

// A drag that leaves the pages, for a margin or the bars above and below, has
// the browser select everything up to there: other pages, whole. What was meant
// is what was covered when it left.
function takeSelection(byPointer) {
  if (!changed) return;
  changed = false;
  const selection = getSelection();
  if (!selection.rangeCount || selection.isCollapsed) return;
  const range = byPointer && !overPage ? good : selectedRange();
  if (!range) return;
  if (!touch) { // which would lose its handles
    selection.removeAllRanges();
    selection.addRange(range.cloneRange());
  }
  const quote = selection.toString().replace(/\s+/g, " ").trim();
  if (!quote) return;
  const first = pageOf(range.startContainer);
  const final = pageOf(range.endContainer);
  send({ first, last: final, quote, beside: others() }, partsOf(range, first, final));
}
document.addEventListener("pointerup", (event) => {
  pressed = false;
  overPage = pageOf(event.target) !== null;
  if (event.pointerType !== "touch") setTimeout(() => takeSelection(true));
});
$("scroller").addEventListener("keyup", () => setTimeout(() => takeSelection(false)));

// The pages far from this one have no text yet, so "all" can only be the page.
$("scroller").addEventListener("keydown", (event) => {
  if (event.key.toLowerCase() !== "a" || !(event.ctrlKey || event.metaKey)) return;
  event.preventDefault();
  const layer = textLayer(viewer.currentPageNumber);
  if (!layer) return;
  getSelection().selectAllChildren(layer);
  changed = true; // the browser's own event can come after the key is let go
});

$("passage-clear").addEventListener("click", () => {
  getSelection().removeAllRanges();
  send({ clear: current });
});

// ---- starting --------------------------------------------------------------

// Kept up to date, because a selection made in another reader replaces this one.
let lost = false;
let unopened = ""; // why the document could not be, which nothing here mends
const refresh = () =>
  inTurn(async () => {
    if (lost && !library) return; // that server is gone for good
    try {
      const state = await (await api("state")).json();
      if (lost) {
        lost = false;
        showError(unopened);
        $("empty").hidden = current !== null;
      }
      document.title = state.title;
      $("title").textContent = state.title;
      if ((state.selection?.id ?? null) !== current && !pressed) {
        // Left selected, the old passage could not be dragged over again: the
        // browser takes a drag that starts on selected text as moving it.
        if (current) getSelection().removeAllRanges();
        showPassage(state.selection);
      } else if (state.selection?.id === current && current) {
        showPassage(state.selection); // what is open beside it may have changed
      }
    } catch (error) {
      if (lost) return;
      lost = true;
      showPassage(null);
      $("empty").hidden = true;
      showError(
        !(error instanceof TypeError)
          ? error.message
          : library
            ? "The library page is not running. Selecting works again once it is."
            : "This reader has stopped. Open the document again to select in it.",
      );
    }
  });
refresh();
setInterval(refresh, 2000);
window.addEventListener("focus", refresh);

// Held open for as long as the page is, so that the server can tell when to quit.
// The library stays up by itself.
if (!library) api("presence").then((response) => response.text()).catch(() => {});

if (library && localStorage.getItem(remembered)) setBook(true);
openDocument().then(tellPage).catch((error) => {
  unopened = `Could not open the document: ${error.message}`;
  showError(unopened);
});
