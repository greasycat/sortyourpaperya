// A note as a page: markdown, with maths. The three libraries are plain scripts,
// which library.html loads before this.

const { marked, katex, DOMPurify } = globalThis;

const math = (text, displayMode) =>
  katex.renderToString(text, { displayMode, throwOnError: false, strict: "ignore", errorColor: "inherit" });

// Pandoc's rule for a single dollar sign, so that "$5 and $10" stays money: no
// space just inside either one, and no digit after the second.
const INLINE = [
  [/^\$\$((?:\\[^]|[^\\$])+)\$\$/, true],
  [/^\$(?![\s$])((?:\\[^]|[^\\$])*?(?:\\[^]|[^\\$\s]))\$(?![\d$])/, false],
  [/^\\\(([^]+?)\\\)/, false],
];
const BLOCK = /^ {0,3}(?:\$\$((?:(?!\n[ \t]*\n)[^])+?)\$\$|\\\[((?:(?!\n[ \t]*\n)[^])+?)\\\])[ \t]*(?:\n+|$)/;

marked.use({
  extensions: [
    {
      // A block of its own, or a line of it starting with "-" would be a list.
      name: "mathBlock",
      level: "block",
      start(src) {
        const found = /\n {0,3}(?:\$\$|\\\[)/.exec(src);
        return found ? found.index + 1 : undefined;
      },
      tokenizer(src) {
        const found = BLOCK.exec(src);
        return found ? { type: "mathBlock", raw: found[0], text: found[1] ?? found[2] } : undefined;
      },
      renderer: ({ text }) => `<div class="math">${math(text, true)}</div>`,
    },
    {
      name: "math",
      level: "inline",
      start(src) {
        const found = /\$|\\\(/.exec(src);
        return found ? found.index : undefined;
      },
      tokenizer(src) {
        for (const [pattern, display] of INLINE) {
          const found = pattern.exec(src);
          if (found) return { type: "math", raw: found[0], text: found[1], display };
        }
      },
      renderer: ({ text, display }) => math(text, display),
    },
  ],
  tokenizer: {
    // Notes are not written in HTML, and "<S, A, R>" in one is not a tag. `false`
    // is marked's own way with it, and nothing is "this is text".
    html: (src) => (/^\s*<!--/.test(src) ? false : undefined),
    tag: (src) => (/^<(?:!--|\/?(?:br|sub|sup)\s*\/?>)/i.test(src) ? false : undefined),
  },
  renderer: {
    image: ({ text }) => DOMPurify.sanitize(text, { ALLOWED_TAGS: [] }), // nothing is loaded from elsewhere
    checkbox: ({ checked }) => (checked ? "☑\uFE0E " : "☐\uFE0E "),
  },
});

export function renderNote(markdown) {
  const note = document.createElement("div");
  note.className = "note";
  note.innerHTML = DOMPurify.sanitize(marked.parse(markdown), {
    FORBID_TAGS: ["style", "form", "input", "button", "img", "audio", "video"],
    FORBID_ATTR: ["id"],
  });
  for (const link of note.querySelectorAll("a[href]")) {
    // One to a file beside the note leads nowhere from here.
    if (!/^(?:https?|mailto):/i.test(link.getAttribute("href"))) { link.removeAttribute("href"); continue; }
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  for (const table of note.querySelectorAll("table")) {
    const across = document.createElement("div"); // a wide one scrolls by itself
    across.className = "across";
    table.replaceWith(across);
    across.append(table);
  }
  return note;
}
