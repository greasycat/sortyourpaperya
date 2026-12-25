// The library as a list. A document is pushed in over it: a frame holding the
// page `sypy reader` serves, which calls back through `window.library`.

import { renderNote } from "/web/notes.js";

const $ = (id) => document.getElementById(id);
const ROW = 68; // the height of a row, as library.css has it
const CROSS = "M7 7l10 10M17 7L7 17";

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

function icon(path) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
  line.setAttribute("d", path);
  svg.append(line);
  return svg;
}

// On another device: what "Open" starts would appear on the library's machine.
const away = location.hostname !== "127.0.0.1";
document.body.classList.toggle("away", away);

const plural = (count) => `${count} document${count === 1 ? "" : "s"}`;

// ---- the server ------------------------------------------------------------

let token = localStorage.getItem("sypy-token") ?? "";

async function api(path, body) {
  let response;
  try {
    response = await fetch(`/api/${path}`, {
      headers: { "x-sypy-token": token },
      ...(body && { method: "POST", body: JSON.stringify(body) }),
    });
  } catch {
    throw new Error("The library page is not running.");
  }
  const said = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw Object.assign(new Error(said.error || `the server answered ${response.status}`), {
      status: response.status,
    });
  }
  return said;
}

// `sypy web` opens an address that works once. Trade it for the token, which
// this browser then keeps, so the plain address works from here on.
async function enter() {
  const given = new URLSearchParams(location.hash.slice(1));
  if (!given.has("once")) return;
  const before = token;
  token = given.get("once");
  given.delete("once");
  history.replaceState(null, "", given.size ? `#${given}` : "/");
  try {
    token = (await api("enter", {})).token;
    localStorage.setItem("sypy-token", token);
  } catch {
    token = before; // used already, by a reload: this browser may be in anyway
  }
}

// ---- what is shown ---------------------------------------------------------

let version = "";
let papers = []; // each with `text`, what a search looks in
let byId = new Map();
let shown = [];
const picked = new Set();

const byText = (of) => (a, b) => of(a).localeCompare(of(b), undefined, { numeric: true });
const title = (paper) => paper.title;
const lastName = (paper) => paper.authors[0]?.split(" ").at(-1) ?? "";

// `missing` go last whichever way round the order is.
const SORTS = {
  added: { name: "Newest", compare: (a, b) => b.added - a.added, missing: (p) => !p.added },
  changed: { name: "Recently changed", compare: (a, b) => b.changed - a.changed, missing: (p) => !p.changed },
  title: { name: "Title", compare: byText(title), missing: () => false },
  author: { name: "Author", compare: byText(lastName), missing: (p) => !p.authors.length },
  year: { name: "Year", compare: (a, b) => b.year - a.year, missing: (p) => !p.year },
  size: { name: "Size", compare: (a, b) => b.size - a.size, missing: (p) => !p.size },
};

let bare = true; // nothing looked for yet: only the search is shown

const view = { sort: "added", reversed: false, query: "", category: [], from: null, to: null };
try {
  const kept = JSON.parse(localStorage.getItem("sypy-sort"));
  if (kept && Object.hasOwn(SORTS, kept.sort)) Object.assign(view, { sort: kept.sort, reversed: Boolean(kept.reversed) });
} catch { /* nothing kept that can be read */ }

const under = (paper, path) => path.every((tag, depth) => paper.tags[depth] === tag);

// As `find`: every word somewhere, in any of the fields.
function matching(query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return (paper) => words.every((word) => paper.text.includes(word));
}

function arrange() {
  if (bare) { shown = []; return; }
  const matches = matching(view.query);
  const { compare, missing } = SORTS[view.sort];
  const way = view.reversed ? -1 : 1;
  shown = papers
    .filter(
      (paper) =>
        under(paper, view.category) &&
        (view.from === null || paper.year >= view.from) &&
        (view.to === null || (paper.year && paper.year <= view.to)) &&
        matches(paper),
    )
    .sort((a, b) => missing(a) - missing(b) || (missing(a) ? 0 : way * compare(a, b)) || byText(title)(a, b));
}

function update({ top = false } = {}) {
  const on = shown[at]?.id;
  document.body.classList.toggle("bare", bare);
  $("query").placeholder = !bare || !papers.length ? "Title, author, keyword, year" : `Search ${plural(papers.length)}, or Enter for all`;
  arrange();
  at = top ? -1 : shown.findIndex((paper) => paper.id === on); // the same document, wherever it is now
  const all = shown.length === papers.length;
  $("count").textContent = all ? papers.length : `${shown.length} of ${papers.length}`;
  $("sort-name").textContent = SORTS[view.sort].name;
  drawChips();
  drawChosen();
  $("nothing").hidden = shown.length > 0 || (bare && papers.length > 0);
  if (!shown.length) $("nothing").textContent = papers.length ? "Nothing matches." : "Nothing is filed here yet.";
  $("list").style.height = `${shown.length * ROW}px`;
  if (top) $("shelf").scrollTop = 0;
  drawRows(true);
}

// ---- the rows --------------------------------------------------------------
//
// Only the ones in sight exist. Each is placed by its number in the list, and
// that place is animated by the stylesheet, so a new order moves the rows that
// are in it both before and after.

const rows = new Map();
let at = -1; // the row the keyboard is on

function drawRows(changed) {
  const shelf = $("shelf");
  const first = Math.max(0, Math.floor((shelf.scrollTop - $("list").offsetTop) / ROW) - 4);
  const last = Math.min(shown.length, first + Math.ceil(shelf.clientHeight / ROW) + 9);
  const wanted = new Set();
  let arrivals = 0;
  let above = null;
  for (let index = first; index < last; index++) {
    const paper = shown[index];
    wanted.add(paper.id);
    let row = rows.get(paper.id);
    if (!row) {
      row = makeRow(paper);
      rows.set(paper.id, row);
      if (changed) {
        row.classList.add("new");
        row.style.setProperty("--n", Math.min(arrivals++, 14));
        row.addEventListener("animationend", () => row.classList.remove("new"), { once: true });
      }
      row.style.setProperty("--y", `${index * ROW}px`);
      above ? above.after(row) : $("list").prepend(row);
    } else {
      if (row.paper !== paper) fillRow(row, paper);
      row.style.setProperty("--y", `${index * ROW}px`);
    }
    above = row;
    row.setAttribute("aria-posinset", index + 1);
    row.setAttribute("aria-setsize", shown.length);
    row.classList.toggle("at", index === at);
    const chosen = picked.has(paper.id);
    row.classList.toggle("picked", chosen);
    row.querySelector("input").checked = chosen;
  }
  for (const [id, row] of rows) {
    if (wanted.has(id)) continue;
    rows.delete(id);
    if (!changed) { row.remove(); continue; }
    row.classList.add("gone");
    setTimeout(() => row.remove(), 250);
  }
  if (changed) {
    clearTimeout(settling);
    settling = setTimeout(putInOrder, 800);
  }
}

// Tab and a screen reader go by the order in the document, not by the place on
// the screen. Put right only once the rows have moved, because taking one out
// to put it elsewhere stops its animation; and round the one with the focus,
// which would lose it.
let settling;
function putInOrder() {
  const inOrder = shown.map((paper) => rows.get(paper.id)).filter(Boolean);
  if (inOrder.every((row, index) => !index || inOrder[index - 1].compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING)) return;
  const kept = inOrder.findIndex((row) => row.contains(document.activeElement));
  inOrder.forEach((row, index) => {
    if (index < kept) inOrder[kept].before(row);
    else if (index > kept) $("list").append(row);
  });
}

// The keyboard is on whichever row has the focus, however it got there.
$("list").addEventListener("focusin", (event) => {
  const id = event.target.closest(".row").paper.id;
  at = shown.findIndex((paper) => paper.id === id);
  for (const row of rows.values()) row.classList.toggle("at", row.paper.id === id);
});

function makeRow(paper) {
  const box = make("input", { type: "checkbox" });
  const what = make("a", { className: "what" }, make("b"), make("span"));
  const row = make("li", { className: "row" }, make("label", { className: "pick" }, box), what, make("span", { className: "where" }), icon("M9 6l6 6-6 6"));
  fillRow(row, paper);
  return row;
}

function byline({ authors, year }) {
  const by = authors.length > 3 ? `${authors.slice(0, 2).join(", ")} and ${authors.length - 2} more` : authors.join(", ");
  return [by, year].filter(Boolean).join("  ·  ");
}

function fillRow(row, paper) {
  row.paper = paper;
  row.querySelector("b").textContent = paper.title;
  row.querySelector(".what span").textContent = byline(paper) || paper.file || "";
  row.querySelector(".where").textContent = paper.tags.join(" / ");
  row.querySelector(".where").title = paper.tags.join(" / ");
  row.querySelector("a").href = `#paper=${paper.id}`;
  row.querySelector("input").ariaLabel = `Select ${paper.title}`;
}

let drawing = false;
$("shelf").addEventListener("scroll", () => {
  if (drawing) return;
  drawing = true;
  requestAnimationFrame(() => { drawing = false; drawRows(false); });
});
new ResizeObserver(() => drawRows(false)).observe($("shelf"));

let lastPicked = null;
$("list").addEventListener("click", (event) => {
  const row = event.target.closest(".row");
  if (!row) return;
  if (event.target.closest(".pick")) {
    if (event.target.tagName !== "INPUT") return; // the label sends a click on to it
    pick(row.paper.id, event.target.checked, event.shiftKey);
  } else if (!event.target.closest("a")) {
    location.hash = `paper=${row.paper.id}`;
  }
});

function pick(id, on, through = false) {
  const here = shown.findIndex((paper) => paper.id === id);
  const there = shown.findIndex((paper) => paper.id === lastPicked);
  const reach = through && there >= 0 ? shown.slice(Math.min(here, there), Math.max(here, there) + 1) : [shown[here]];
  for (const paper of reach) on ? picked.add(paper.id) : picked.delete(paper.id);
  lastPicked = id;
  drawChosen();
  drawRows(false);
}

// ---- sorting, filtering, searching -----------------------------------------

// Popovers are placed under the button that opens them, by its right edge.
for (const [button, menu] of [["sort", "sort-menu"], ["filter", "filter-menu"]]) {
  $(menu).addEventListener("beforetoggle", (event) => {
    if (event.newState !== "open") return;
    const { bottom, right } = $(button).getBoundingClientRect();
    $(menu).style.top = `${bottom + 14}px`;
    $(menu).style.right = `${Math.max(8, document.documentElement.clientWidth - right)}px`;
    menu === "sort-menu" ? drawSorts() : drawCategories();
  });
}

function drawSorts() {
  $("sort-menu").replaceChildren(
    ...Object.entries(SORTS).map(([key, { name }]) => {
      const on = key === view.sort;
      const item = make("button", { type: "button", role: "menuitemradio", ariaChecked: String(on) }, name);
      if (on) item.append(make("span", { ariaLabel: view.reversed ? "reversed" : "" }, view.reversed ? "↑" : "↓"));
      item.addEventListener("click", () => {
        view.reversed = on && !view.reversed; // the same one again turns it round
        view.sort = key;
        localStorage.setItem("sypy-sort", JSON.stringify({ sort: view.sort, reversed: view.reversed }));
        if (!on) $("sort-menu").hidePopover();
        else drawSorts();
        update({ top: true });
      });
      return item;
    }),
  );
}

const opened = new Set(); // branches of the category tree, by path

function drawCategories() {
  const tree = { count: 0, below: new Map() };
  for (const { tags } of papers) {
    let node = tree;
    for (const tag of tags) {
      if (!node.below.has(tag)) node.below.set(tag, { count: 0, below: new Map() });
      node = node.below.get(tag);
      node.count++;
    }
  }
  const draw = (node, path) =>
    [...node.below].sort(([a], [b]) => a.localeCompare(b)).flatMap(([tag, child]) => {
      const here = [...path, tag];
      const key = here.join("/");
      if (under({ tags: view.category }, here)) opened.add(key);
      const twist = make("button", { type: "button", className: `twist round${child.below.size ? "" : " leaf"}`, ariaLabel: `Show what is in ${tag}`, ariaExpanded: String(opened.has(key)) }, icon("M9 6l6 6-6 6"));
      const chosen = view.category.join("/") === key;
      const name = make("button", { type: "button", className: "name", ariaPressed: String(chosen) }, make("span", {}, tag), make("span", {}, String(child.count)));
      name.addEventListener("click", () => {
        view.category = chosen ? [] : here;
        drawCategories();
        update({ top: true });
      });
      const branch = make("div", { className: "branch" }, twist, name);
      if (!child.below.size) return [branch];
      const below = make("div", { className: `under${opened.has(key) ? " open" : ""}` }, make("div", {}, ...draw(child, here)));
      twist.addEventListener("click", () => {
        const open = below.classList.toggle("open");
        twist.ariaExpanded = String(open);
        open ? opened.add(key) : opened.delete(key);
      });
      return [branch, below];
    });
  $("categories").replaceChildren(...draw(tree, []));
  $("from").value = view.from ?? "";
  $("to").value = view.to ?? "";
}

for (const end of ["from", "to"]) {
  $(end).addEventListener("input", () => {
    const year = $(end).valueAsNumber;
    // Nothing is from the year 20: wait for the rest of it.
    view[end] = year >= 1000 ? year : null;
    update({ top: true });
  });
}

function drawChips() {
  const chip = (text, clear) => {
    const made = make("button", { type: "button", className: "chip", ariaLabel: `Stop filtering by ${text}` }, text, icon(CROSS));
    made.addEventListener("click", () => { clear(); update({ top: true }); });
    return made;
  };
  const chips = [];
  if (view.category.length) chips.push(chip(view.category.join(" / "), () => { view.category = []; }));
  if (view.from !== null || view.to !== null) {
    const years = view.from === null ? `until ${view.to}` : view.to === null ? `since ${view.from}` : `${view.from}–${view.to}`;
    chips.push(chip(years, () => { view.from = view.to = null; }));
  }
  $("filter").classList.toggle("on", chips.length > 0);
  // Left alone when they say the same, or each keystroke would animate them.
  const said = (of) => [...of].map((one) => one.textContent).join("\n");
  if (said(chips) !== said($("chips").children)) $("chips").replaceChildren(...chips);
}

// Erasing the words leaves the list, whole: they are on their way to others.
// Only `closeSearch` goes back to the search alone, and drops the filters too,
// which would otherwise be on with nothing to show it.
function search(query = $("query").value) {
  $("query").value = view.query = query;
  bare = false;
  update({ top: true });
}
function closeSearch() {
  $("query").value = view.query = "";
  Object.assign(view, { category: [], from: null, to: null });
  bare = true;
  update({ top: true });
  $("query").focus({ preventScroll: true });
}
$("search-close").addEventListener("click", closeSearch);
$("query").addEventListener("input", () => search());

// ---- acting on the selection -----------------------------------------------

function drawChosen() {
  for (const id of picked) if (!byId.has(id)) picked.delete(id);
  document.body.classList.toggle("choosing", picked.size > 0);
  $("chosen").inert = !picked.size || document.body.classList.contains("pushed");
  if (picked.size) $("chosen-count").textContent = `${picked.size} selected`;
  $("chosen-all").textContent = shown.length === papers.length ? "Select all" : `Select these ${shown.length}`;
  $("chosen-all").disabled = shown.every((paper) => picked.has(paper.id));
}

let fading;
function say(text, { stay = false } = {}) {
  clearTimeout(fading);
  $("toast").textContent = text;
  $("toast").classList.toggle("shown", Boolean(text));
  if (text && !stay) fading = setTimeout(() => $("toast").classList.remove("shown"), 2600 + 45 * text.length);
}

// One request a document, so that one refusing does not strand the rest, and so
// that there is something to count while the model is asked.
async function each(ids, doing, done, act) {
  const failed = [];
  const answers = [];
  for (const [index, id] of ids.entries()) {
    say(ids.length > 1 ? `${doing}  ${index + 1} of ${ids.length}` : `${doing}…`, { stay: true });
    try {
      answers.push([byId.get(id), await act(id)]);
    } catch (error) {
      failed.push(`${byId.get(id)?.title ?? id}: ${error.message}`);
    }
  }
  const lines = [];
  if (answers.length) lines.push(done(answers));
  if (failed.length) lines.push(`${plural(failed.length)} failed`, ...failed.slice(0, 4));
  say(lines.join("\n"));
  await refresh();
  return answers.map(([paper]) => paper.id);
}

const answered = (dialog) =>
  new Promise((resolve) => {
    dialog.returnValue = "";
    dialog.addEventListener("close", () => resolve(dialog.returnValue), { once: true });
    dialog.showModal();
  });

async function move(ids) {
  $("move-title").textContent = ids.length === 1 ? "Move to a category" : `Move ${plural(ids.length)}`;
  $("category").value = ids.length === 1 ? byId.get(ids[0]).tags.join("/") : "";
  $("cost").textContent = `The model takes what you type as a hint, and is sent ${ids.length === 1 ? "1 request" : `${ids.length} requests, one each`}.`;
  drawSuggestions(true);
  const promise = answered($("move"));
  $("category").select();
  const answer = await promise;
  if (!answer) return;
  const category = $("category").value.trim();
  const ask = answer === "ask";
  const gone = await each(
    ids,
    ask ? "Asking the model" : "Moving",
    (answers) =>
      ask
        ? answers.map(([paper, said]) => `${paper.title} → ${said.category.join(" / ")}`).slice(0, 6).join("\n")
        : `Moved ${answers.length === 1 ? "" : `${plural(answers.length)} `}to ${answers[0][1].category.join(" / ")}`,
    (id) => api(`paper/${id}/retag`, { category, ask }),
  );
  gone.forEach((id) => picked.delete(id));
  update();
}

function drawSuggestions(all = false) {
  const typed = $("category").value.trim().toLowerCase();
  $("move-to").disabled = !typed;
  const paths = [...new Set(papers.map((paper) => paper.tags.join("/")).filter(Boolean))].sort();
  $("suggestions").replaceChildren(
    ...paths.filter((path) => all || path.toLowerCase().includes(typed)).map((path) => {
      const choice = make("button", { type: "button" }, path.replaceAll("/", " / "));
      choice.addEventListener("click", () => {
        $("category").value = path;
        $("move-to").disabled = false;
        $("move-to").focus();
      });
      return choice;
    }),
  );
}
$("category").addEventListener("input", () => drawSuggestions());
$("category").addEventListener("keydown", (event) => {
  // Not the first button of the form, which is Cancel.
  if (event.key !== "Enter") return;
  event.preventDefault();
  if (!$("move-to").disabled) $("move").close("move");
});

async function remove(ids) {
  $("delete-title").textContent = `Delete ${plural(ids.length)}?`;
  const names = ids.slice(0, 5).map((id) => make("li", {}, byId.get(id).title));
  if (ids.length > 5) names.push(make("li", {}, `and ${ids.length - 5} more`));
  $("delete-names").replaceChildren(...names);
  if ((await answered($("delete"))) !== "delete") return;
  const gone = await each(ids, "Deleting", (answers) => `Deleted ${plural(answers.length)}`, (id) => api(`paper/${id}/remove`, {}));
  drop(gone);
}

const openOutside = (ids) =>
  each(ids, "Opening", (answers) => `Opened ${plural(answers.length)}`, (id) => api(`paper/${id}/open`, {}));

const chosenIds = () => [...picked];
$("chosen-all").addEventListener("click", () => { shown.forEach((paper) => picked.add(paper.id)); drawChosen(); drawRows(false); });
$("chosen-none").addEventListener("click", () => { picked.clear(); drawChosen(); drawRows(false); });
$("chosen-read").addEventListener("click", () => { location.hash = addressOf(chosenIds()); });
$("chosen-open").addEventListener("click", () => openOutside(chosenIds()));
$("chosen-move").addEventListener("click", () => move(chosenIds()));
$("chosen-delete").addEventListener("click", () => remove(chosenIds()));

// ---- a document, pushed in -------------------------------------------------

// Several can be, each in a tab. The tabs are drawn by the frames, in the bar
// over the document, and kept in the address, so that a reload or the browser's
// own back and forward bring them back.

let open = null; // the one in front
let tabs = []; // all of them, in order
const frames = new Map(); // by id; a tab not looked at yet has none
let fromList = false; // whether going back in the history is going to the list
let leaving = false; // asked to go back, which happens a moment later
let emptying;

function addressOf(ids, front = ids[0]) {
  if (!ids.length) return "/";
  return `#paper=${ids.join(",")}${front === ids[0] ? "" : `&at=${front}`}`;
}

function show(ids, front) {
  leaving = false;
  const known = ids.filter((id) => byId.has(id));
  if (known.length < ids.length) {
    say(known.length ? "Some of those documents are not in the library." : "That document is not in the library.");
    history.replaceState(null, "", addressOf(known));
  }
  const id = known.includes(front) ? front : (known[0] ?? null);
  const before = tabs.join();
  tabs = known;
  if (id && tabs.join() !== before) {
    // What an agent is told of a passage selected before this.
    api("tabs", { papers: tabs }).catch(() => {});
  }
  if (id) {
    for (const [other, frame] of frames) {
      if (tabs.includes(other)) continue;
      frame.remove();
      frames.delete(other);
    }
  }
  if (id !== open) bringForward(id);
  for (const frame of frames.values()) frame.contentWindow?.drawTabs?.();
}

function bringForward(id) {
  const paper = byId.get(id);
  const was = open;
  open = id;
  document.body.classList.toggle("pushed", Boolean(id));
  $("shelf").inert = Boolean(id);
  $("paper").inert = !id;
  // If it was a textbook, it is not what is being read now. The one in front says for itself.
  if (was !== null) api(`paper/${was}/book`, { page: null }).catch(() => {});
  drawChosen();
  drawAbout();
  clearTimeout(emptying);
  if (!id) {
    document.title = "Library";
    emptying = setTimeout(() => { $("paper").replaceChildren(); frames.clear(); }, 560);
    at = shown.findIndex((one) => one.id === was);
    drawRows(false);
    (rows.get(was)?.querySelector("a") ?? $("query")).focus({ preventScroll: true });
    return;
  }
  document.title = paper.title;
  if (was === null) {
    // Anything here is from before, on its way out.
    $("paper").replaceChildren(make("p", { className: "coming" }, paper.title));
    frames.clear();
  }
  const present = () => {
    if (open !== id) return;
    // The one before stays in sight until this one can take its place.
    for (const [other, one] of frames) one.classList.toggle("on", other === id);
    frame.focus();
  };
  let frame = frames.get(id);
  if (frame) {
    if (frame.classList.contains("ready")) present();
    return;
  }
  // Its address is set before it is added, so that it is no step in the history.
  frame = make("iframe", { src: `/read/${id}`, title: paper.title });
  frame.addEventListener("load", () => { frame.classList.add("ready"); present(); });
  frames.set(id, frame);
  $("paper").append(frame);
}

function wanted() {
  const given = new URLSearchParams(location.hash.slice(1));
  return [[...new Set((given.get("paper") ?? "").split(",").filter(Boolean))], given.get("at")];
}
window.addEventListener("hashchange", () => {
  // An address from `sypy web`, given to a tab that is already here.
  if (new URLSearchParams(location.hash.slice(1)).has("once")) { location.reload(); return; }
  if (!version) return; // `refresh` opens it, once there is a list to find it in
  fromList = open === null && wanted()[0].length > 0;
  show(...wanted());
});

// Another tab in front, or other tabs, is no step in the history: going back
// goes to the list from wherever one has got to.
function arrangeTabs(ids, front) {
  history.replaceState(null, "", addressOf(ids, front));
  show(ids, front);
}

function drop(ids) {
  if (open === null || !ids.some((id) => tabs.includes(id))) return;
  const left = tabs.filter((id) => !ids.includes(id));
  if (!left.length) { back(); return; }
  // In front comes the one that takes its place, or the last.
  const next = tabs.slice(tabs.indexOf(open)).find((id) => left.includes(id)) ?? left.at(-1);
  arrangeTabs(left, next);
}

function drawAdding() {
  const matches = matching($("add-query").value);
  const found = papers.filter((paper) => !tabs.includes(paper.id) && matches(paper)).sort(SORTS.added.compare);
  $("add-found").scrollTop = 0;
  $("add-found").replaceChildren(
    ...found.slice(0, 60).map((paper) => {
      const choice = make("button", { type: "button" }, paper.title, make("span", {}, byline(paper) || paper.file || ""));
      choice.addEventListener("click", () => {
        $("add").close();
        arrangeTabs([...tabs, paper.id], paper.id);
      });
      return choice;
    }),
    ...(found.length ? [] : [make("p", {}, "Nothing matches.")]),
  );
}
$("add-query").addEventListener("input", drawAdding);
$("add").addEventListener("keydown", (event) => {
  const choices = [...$("add-found").querySelectorAll("button")];
  const on = choices.indexOf(document.activeElement);
  if (event.key === "Enter" && on < 0) choices[0]?.click();
  else if (event.key === "ArrowDown") choices[Math.min(on + 1, choices.length - 1)]?.focus();
  else if (event.key === "ArrowUp") (choices[on - 1] ?? $("add-query")).focus();
  else return;
  event.preventDefault();
});
$("add").addEventListener("click", (event) => { if (event.target === $("add")) $("add").close(); });

function back() {
  if (open === null || leaving) return;
  if (fromList) { leaving = true; history.back(); return; }
  history.replaceState(null, "", "/");
  show([]);
}

function toggleInfo() {
  const on = document.body.classList.toggle("informed");
  localStorage.setItem("sypy-info", on ? "1" : "");
  drawAbout();
}
document.body.classList.toggle("informed", Boolean(localStorage.getItem("sypy-info")));

const forms = new Map(); // the tags being edited, by document, until saved or cancelled

async function drawAbout() {
  const paper = byId.get(open);
  const about = $("about");
  about.inert = !paper || !document.body.classList.contains("informed");
  if (!paper) return;
  if (forms.get(paper.id)?.isConnected && about.dataset.whole === paper.id) return; // someone is typing in it
  about.dataset.whole = about.inert ? "" : paper.id;
  const findChip = (text, act) => {
    const made = make("button", { type: "button", className: "chip" }, text);
    made.addEventListener("click", () => { back(); act(); });
    return made;
  };
  const look = (text) => findChip(text, () => search(text));
  const action = (name, act, danger) => {
    const made = make("button", { type: "button", className: danger ? "danger" : "" }, name);
    made.addEventListener("click", () => act([paper.id]));
    return made;
  };
  const date = (when) => new Date(when).toLocaleDateString(undefined, { dateStyle: "medium" });
  const part = (name, ...what) => (what.length ? [make("h3", {}, name), ...what] : []);
  const chips = (items) => (items.length ? [make("div", { className: "chips" }, ...items)] : []);
  const tagged = make("div", { id: "tagged" });
  const edit = (name, field) => {
    const pencil = make("button", { type: "button", className: "round", ariaLabel: `Edit the ${name.toLowerCase()}`, title: `Edit the ${name.toLowerCase()}` }, icon("M4 20l1-4.5L16.5 4 20 7.5 8.5 19 4 20z"));
    pencil.addEventListener("click", () => editTags(paper, tagged, field));
    return make("h3", {}, name, pencil);
  };
  tagged.append(
    edit("Category", "category"),
    ...chips(paper.tags.length ? [findChip(paper.tags.join(" / "), () => { view.category = paper.tags; bare = false; update({ top: true }); })] : []),
    edit("Keywords", "keywords"),
    ...chips(paper.keywords.map(look)),
  );
  if (forms.has(paper.id)) tagged.replaceChildren(forms.get(paper.id));
  const notes = make("div");
  about.replaceChildren(
    make("h2", {}, paper.title),
    make("p", {}, [paper.year, paper.size && `${(paper.size / 1e6).toFixed(1)} MB`].filter(Boolean).join("  ·  ")),
    make("div", { className: "actions" }, ...(away ? [] : [action("Open", openOutside)]), action("Move", move), action("Delete", remove, true)),
    ...part("Authors", ...chips(paper.authors.map(look))),
    tagged,
    ...part("Filed", make("p", {}, [paper.added && date(paper.added), paper.file].filter(Boolean).join("\n"))),
    notes,
  );
  if (about.inert) return;
  try {
    const found = (await api(`paper/${paper.id}/notes`)).notes;
    notes.append(...part("Notes", ...found.map(({ name, text }) => {
      const note = make("details", {}, make("summary", {}, name));
      note.addEventListener("toggle", () => note.append(renderNote(text)), { once: true });
      return note;
    })));
  } catch (error) {
    notes.append(...part("Notes", make("p", {}, error.message)));
  }
}

// The tags, in place of themselves, as fields. Both are saved in one go: a
// change goes through the watcher, which may be slow to come to it.
function editTags(paper, place, first) {
  let keywords = [...paper.keywords];
  const chips = make("div", { className: "chips" });
  const drawKeywords = () =>
    chips.replaceChildren(...keywords.map((keyword) => {
      const chip = make("button", { type: "button", className: "chip", ariaLabel: `Remove ${keyword}` }, keyword, icon(CROSS));
      chip.addEventListener("click", () => { keywords = keywords.filter((one) => one !== keyword); drawKeywords(); fields.keywords.focus(); });
      return chip;
    }));
  const add = (...added) => {
    for (const one of added) {
      if (!keywords.some((other) => other.toLowerCase() === one.toLowerCase())) keywords.push(one);
    }
    fields.keywords.value = "";
    drawKeywords();
  };
  // Several at once, as they are pasted from a paper.
  const typed = () => fields.keywords.value.split(/[,;]/).map((part) => part.trim().replace(/\s+/g, " ")).filter(Boolean);
  const field = (label, placeholder) => make("input", { className: "field", type: "text", ariaLabel: label, placeholder, autocomplete: "off", spellcheck: false });
  const fields = { category: field("Category", "Category / Subcategory"), keywords: field("Add a keyword", "Add a keyword") };
  fields.category.value = paper.tags.join(" / ");

  const save = make("button", { type: "submit", className: "primary" }, "Save");
  const cancel = make("button", { type: "button" }, "Cancel");
  const form = make("form", { className: "tags" },
    make("h3", {}, "Category"), fields.category, suggesting(fields.category, () => categories(), (path) => { fields.category.value = path; }),
    make("h3", {}, "Keywords"), chips, fields.keywords, suggesting(fields.keywords, () => knownKeywords().filter((one) => !keywords.includes(one)), add),
    make("div", { className: "answers" }, cancel, save),
  );
  forms.set(paper.id, form);
  const done = () => { forms.delete(paper.id); if (open === paper.id) drawAbout(); };
  cancel.addEventListener("click", done);
  form.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target === fields.keywords && fields.keywords.value.trim()) {
      event.preventDefault();
      add(...typed());
      fields.keywords.dispatchEvent(new Event("input"));
    }
    if (event.key === "Backspace" && event.target === fields.keywords && !fields.keywords.value && !event.repeat) { keywords.pop(); drawKeywords(); }
    if (event.key === "Escape") { event.stopPropagation(); done(); }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    add(...typed()); // typed, and not yet entered
    const category = fields.category.value.split("/").map((tag) => tag.trim()).filter(Boolean).join("/");
    if (!category) { say("A document needs a category."); fields.category.focus(); return; }
    const added = keywords.filter((one) => !paper.keywords.includes(one));
    const removed = paper.keywords.filter((one) => !keywords.includes(one));
    const moved = category !== paper.tags.join("/");
    if (!moved && !added.length && !removed.length) { done(); return; }
    form.inert = true;
    say("Saving…", { stay: true });
    try {
      // Only what was changed here, over what has been since elsewhere.
      await refresh();
      const now = byId.get(paper.id) ?? paper;
      const kept = now.keywords.filter((one) => !removed.includes(one));
      const said = await api(`paper/${paper.id}/retag`, {
        category: moved ? category : now.tags.join("/"),
        ask: false,
        ...((added.length || removed.length) && { keywords: [...kept, ...added] }),
      });
      say(!moved || said.category.join("/") === category ? "Tags saved" : `Tags saved, in ${said.category.join(" / ")}`);
    } catch (error) {
      say(error.message);
      form.inert = false;
      if (form.isConnected) fields[first].focus();
      return;
    }
    await refresh();
    done();
  });
  drawKeywords();
  place.replaceChildren(form);
  fields[first].focus();
}

const categories = () => [...new Set(papers.flatMap(({ tags }) => tags.map((_, depth) => tags.slice(0, depth + 1).join(" / "))))].sort();

function knownKeywords() {
  const counts = new Map();
  for (const { keywords } of papers) for (const one of keywords) counts.set(one, (counts.get(one) ?? 0) + 1);
  return [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a) || a.localeCompare(b));
}

// What there is already that has what is typed in it, so that a tag is used
// again rather than spelt another way. Arrows go into the list, and Enter takes.
function suggesting(input, options, take) {
  const list = make("div", { className: "suggested", hidden: true });
  let known;
  const choices = () => [...list.children];
  const bare = (text) => text.trim().replace(/\s*\/\s*/g, "/"); // "A/B" is "A / B"
  input.addEventListener("focus", () => { known = options(); });
  input.addEventListener("input", () => {
    const typed = bare(input.value).toLowerCase();
    known ??= options();
    const starts = (one) => bare(one).toLowerCase().startsWith(typed);
    // Written with other capitals it is still offered, as it is another tag.
    const found = typed ? known.filter((one) => bare(one).toLowerCase().includes(typed) && bare(one) !== bare(input.value)) : [];
    list.replaceChildren(...found.sort((a, b) => starts(b) - starts(a)).slice(0, 6).map((one) => {
      const choice = make("button", { type: "button" }, one);
      choice.addEventListener("click", () => { take(one); list.hidden = true; input.focus(); });
      return choice;
    }));
    list.hidden = !found.length;
  });
  const move = (event) => {
    if (event.key === "Escape" && !list.hidden) {
      event.preventDefault();
      event.stopPropagation(); // out of the suggestions, and not out of the form
      input.focus();
      list.hidden = true;
      return;
    }
    const by = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (!by || list.hidden) return;
    event.preventDefault();
    (choices()[choices().indexOf(document.activeElement) + by] ?? input).focus();
  };
  const leave = ({ relatedTarget }) => { if (relatedTarget !== input && !list.contains(relatedTarget)) list.hidden = true; };
  list.addEventListener("mousedown", (event) => event.preventDefault()); // which would leave the field, and take the list away
  for (const part of [input, list]) {
    part.addEventListener("keydown", move);
    part.addEventListener("focusout", leave);
  }
  return list;
}

// What the frame may ask of this page.
window.library = {
  token: () => token,
  back,
  toggleInfo,
  hideInfo: () => { if (document.body.classList.contains("informed")) toggleInfo(); },
  tabs: () => tabs.map((id) => ({ id, title: byId.get(id)?.title ?? "", front: id === open })),
  isFront: (id) => id === open,
  turnTo: (id) => arrangeTabs(tabs, id),
  close: (id) => drop([id]),
  add: () => { $("add-query").value = ""; drawAdding(); $("add").showModal(); },
};

// ---- the keyboard, as in `sypy pick` ---------------------------------------

function step(by) {
  if (!shown.length) return;
  at = Math.min(shown.length - 1, Math.max(0, at + by));
  const shelf = $("shelf");
  const top = $("list").offsetTop + at * ROW;
  if (top < shelf.scrollTop + 90) shelf.scrollTop = top - 90;
  if (top + ROW > shelf.scrollTop + shelf.clientHeight - 90) shelf.scrollTop = top + ROW - shelf.clientHeight + 90;
  drawRows(false);
  rows.get(shown[at].id)?.querySelector("a").focus({ preventScroll: true });
}

document.addEventListener("keydown", (event) => {
  if (open !== null && !document.querySelector("dialog[open], :popover-open")) {
    const inside = frames.get(open)?.contentWindow;
    inside?.scrollKey?.(event);
    inside?.bookKey?.(event);
  }
  if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open], :popover-open")) return;
  if (open !== null) {
    if (event.target.tagName === "INPUT") return;
    if (event.key === "Escape") back();
    if (event.key === "i") toggleInfo();
    return;
  }
  const typing = event.target === $("query");
  if (event.key === "Escape") {
    if (!bare) closeSearch();
    else if (picked.size) $("chosen-none").click();
    return;
  }
  const act = {
    ArrowDown: () => (bare ? search() : step(1)),
    ArrowUp: () => step(-1),
    ...(typing
      ? { Enter: () => (bare ? search() : shown.length && (view.query || at >= 0)) && (location.hash = `paper=${shown[Math.max(at, 0)].id}`) }
      : {
          j: () => step(1),
          k: () => step(-1),
          "/": () => $("query").focus({ preventScroll: true }),
          ...(!event.target.closest("button, input") && at >= 0 && at < shown.length && {
            " ": () => pick(shown[at].id, !picked.has(shown[at].id)),
            l: () => { location.hash = `paper=${shown[at].id}`; },
          }),
        }),
  }[event.key];
  if (!act) return;
  event.preventDefault();
  act();
});

// ---- starting, and keeping up ----------------------------------------------

let lost = false;

// Documents are filed while this is open. The version costs the server a look
// at the file's date, so it can be asked for often.
async function refresh() {
  try {
    const said = await api(`papers?known=${encodeURIComponent(version)}`);
    if (lost) say("");
    lost = false;
    if (!said.papers) return;
    const first = !version;
    const before = JSON.stringify(byId.get(open));
    version = said.version;
    papers = said.papers.map((paper) => ({
      ...paper,
      text: [paper.id, paper.title, paper.file, paper.year, ...paper.tags, ...paper.authors, ...paper.keywords].join("\n").toLowerCase(),
    }));
    byId = new Map(papers.map((paper) => [paper.id, paper]));
    for (const id of forms.keys()) if (!byId.has(id)) forms.delete(id);
    update();
    if (first && wanted()[0].length) {
      document.body.classList.add("at-once");
      show(...wanted());
      requestAnimationFrame(() => requestAnimationFrame(() => document.body.classList.remove("at-once")));
    } else if (tabs.some((id) => !byId.has(id))) {
      drop(tabs.filter((id) => !byId.has(id)));
    } else if (open !== null && JSON.stringify(byId.get(open)) !== before) {
      drawAbout(); // and not otherwise: someone may be reading a note in it
    }
  } catch (error) {
    if (error.status === 403) {
      $("count").textContent = "";
      $("nothing").hidden = false;
      $("nothing").replaceChildren("This browser has not been let in yet. Run ", make("code", {}, away ? "sypy web --link" : "sypy web"), away ? " on the computer the library is on, and open the address it prints here." : " in a terminal, once.");
      $("query").disabled = true; // there is nothing here to search
      return "refused";
    }
    if (!lost && !(error.status === 409 && papers.length)) say(error.message, { stay: true });
    lost = true;
  }
}

if (!wanted()[0].length) $("query").focus();
await enter();
if ((await refresh()) !== "refused") {
  let asking = false; // the answer can take long, and one question is enough
  const poll = async () => {
    if (asking || document.hidden) return;
    asking = true;
    await refresh();
    asking = false;
  };
  setInterval(poll, 3000);
  document.addEventListener("visibilitychange", poll);
}
