# sortyourpaperya

Read a folder of PDFs, label each one with an LLM, file it into a library, and
keep doing it as new documents arrive.

Documents are not assumed to be academic papers. Bills, receipts, and manuals
are categorized on their own terms.

The two-stage taxonomy synthesis and placement the Rust implementation had are
not reimplemented. A document's category comes from the single labelling call,
steered by the paths the library already uses.

## What it does

`ingest` walks the input folder, skips anything already known or too large,
pulls text from the first page of each PDF, and sends batches of them to the
model for keywords, a category, and the title, authors, and year the links are
named by — all in one request per batch.

Each request also carries the category paths the library already uses, so a new
document joins an existing branch instead of inventing a parallel one. Without
it an electricity bill and a water bill land under unrelated top-level folders;
with it the second joins the first. Batches within one pass run concurrently and
cannot see each other's choices, so two new documents arriving together can
still diverge — arriving one at a time, as under the watcher, they cannot. Batches run four at a time,
matching the Rust pipeline's ceiling, because the stage is bound by round-trips
rather than tokens.

`watch` does that continuously. Filesystem events are only a wake-up hint — the
folder scan is the source of truth, so the loop stays correct when events are
coalesced, missed, or caused by its own writes. A folder must stop changing for
three seconds before a pass starts, so a PDF still being copied in is never read
half-written.

Every pass says what it filed and where — `filed vaswani_2017_attention-is-all-you-need
under AI/Transformers`, one line per document — and a pass that filed something
also puts it on screen as a desktop notification, since a watcher running as a
service is otherwise only visible in a log nobody is reading at the time. The
category is the part that can be wrong, and this is what makes it noticeable
while it is still one document rather than fifty. Notifications go through
`osascript` on macOS and `notify-send` on Linux; a machine with neither, or a
service that cannot reach a session bus, loses the notification and nothing else.

## What leaves your machine

**Every document you file is sent to OpenAI.** There is no local model and no
offline mode: labelling a document means uploading the text of its first page
(or, for a scan, an image of it) to `api.openai.com`, under the key in your
`.env`. Bills, contracts, medical letters, and anything else that lands in a
watched folder go the same way as a paper does — the watcher does not ask, and
under the service it happens without anyone at the keyboard.

Concretely, each request carries:

- up to 4,000 characters of the document's text, or the first page rendered as
  an image when it carries no text layer
- the filename
- the list of category paths your library already uses, which describes the
  shape of your whole collection

The file itself is never uploaded, and nothing is sent for a document the
library already holds. What OpenAI does with the rest is between you and their
terms; this tool cannot promise anything about it. If that is not acceptable for
a folder, do not point a watch at it.

## What it costs

Two different things bound this, and it is worth keeping them apart. **Paying
twice for the same document** is a defect, and is fixed by banking the model's
answer — the section after this one. **Paying more than you meant to in a day**
is not a defect at all; it is what happens when a watch is pointed somewhere
surprising. That is what the ceiling is for:

```bash
sortyourpaperya budget           # what the last 24 hours cost, against the ceiling
sortyourpaperya budget --reset   # start the window over
```

Requests and tokens are counted in a rolling 24-hour window, machine-wide rather
than per-library, in `~/.local/state/sortyourpaperya/spend.json`. A request that would start
past the ceiling is refused before it is sent, because a limit checked afterwards
has already been paid. The default is 1,000,000 tokens a day and no ceiling on
requests — tokens are what the bill counts, and they catch a restart loop just
as well; set `SYP_MAX_TOKENS_PER_DAY` to change it and `SYP_MAX_REQUESTS_PER_DAY`
to put a request ceiling on too, with `0` turning either off. Embeddings keep
their own ledger beside it (`embedding-spend.json`, 20,000,000 tokens a day,
`SYP_MAX_EMBEDDING_TOKENS_PER_DAY`); `budget` shows both and `--reset` clears both.

Each request also has a retry ceiling and a timeout (`SYP_LLM_MAX_RETRIES`,
default 2; `SYP_LLM_TIMEOUT_SECONDS`, default 120), so one failing or hanging
request gives up instead of holding a pass open and billing for every attempt.

The ceilings bound the damage; they do not price it. This tool does not know
what the model costs, and does not try to guess. Nor is the ceiling a cap on how
much one pass may do: stopping a pass halfway would leave the rest of the folder
unfiled and, in copy mode, never looked at again — the watcher decides there is
work by comparing a folder snapshot against the last one it ran, and a folder it
only half-processed looks unchanged. Request size is capped where it belongs
instead: 20 documents per request, 60,000 characters across a batch, 4,000 per
document, four requests at a time.

## Paying once for a document

A pass calls the model, then copies files, then writes rows. Anything that kills
it in between — a crash, a full disk, `launchctl bootout` — has spent money and
recorded nothing, and under `KeepAlive` the thing that reliably restarts the
watcher is failure. It comes back, finds the same documents pending, and pays
for them again. Repeatably, if whatever killed it is repeatable.

So the model's answer is banked against the document's **contents** the moment
it arrives, before a single file is touched:

```bash
sortyourpaperya cache            # how many answers this library has already paid for
sortyourpaperya cache --forget   # throw them away and ask again
```

Keyed by content hash rather than document id, because the id is minted fresh on
every attempt — the point is to be found again by a pass with no memory of the
one that paid. A scan's page text is banked separately and as soon as it is
read, since reading a scan is the most expensive thing a pass does and the
labelling call after it can fail on its own.

A preview banks its answers too, so looking at what would happen and then
letting it happen is one decision and one charge. That is the only thing a
preview writes: it says nothing about what the library holds, only that a
request has already been paid for.

Answers are reused for 7 days, then asked again — `SYP_LABEL_CACHE_DAYS`, `0`
to turn reuse off, negative to keep them indefinitely. Not forever by default,
because a label is a choice made against the categories the library had at the
time, and a library that has grown since would be steered somewhere else.

This is what makes the daily ceiling a backstop rather than a budget: with it,
the same document is not bought twice, so the ceiling only catches what was
never predicted — a watch pointed at a folder of ten thousand PDFs, a key shared
with something else.

## Backups

```bash
sortyourpaperya backup ~/Backups/sortyourpaperya-2026-08-22
```

The store and the database are only useful together — the store alone is a
folder of documents nothing can find, the database alone is a catalogue of files
that are gone — so one command copies both, along with `bibs/`, which is
hand-made and derivable from nothing. `tree/` is skipped; `sortyourpaperya tree`
rebuilds it.

The database is copied first, and through DuckDB rather than as a file: a
database being written has changes in a log beside it, and a file copy taken at
the wrong moment restores short of its most recent rows or will not open at all.
The ordering matters for the same reason filing writes the file before the row.
If the watcher files something between the two halves, the copy holds a folder
with no row — an orphan, which `sortyourpaperya fsck --adopt` brings back — rather than a
row pointing at a document that no longer exists anywhere.

For a nightly copy, run it from cron or a launchd agent.

## How the library is laid out

Every PDF lives in exactly one place — a single flat folder — and the browsable
folder tree is made only of symlinks over it:

```
library/
  papers.duckdb
  store/
    5112ee75ddcf__Machine Learning__Deep Learning__Transformers/
      vaswani_2017_attention-is-all-you-need.pdf
      notes.md              <- yours, and as durable as the document
      reading-log.md        <- likewise, and a note by any other name
      figure-3.png          <- likewise, though not a note
  tree/
    Machine Learning/Deep Learning/Transformers/
      vaswani_2017_attention-is-all-you-need -> ../../../store/5112ee75ddcf__...
  bibs/
    phd-thesis/
      bib.toml              <- what you cite, and the file you edit
      references.bib        <- generated from it, and the file LaTeX reads
      notes.md              <- about the manuscript
      notes/
        knuth1984texbook.md <- about one thing it cites, in this manuscript
      knuth_1984/
        knuth_1984_the-texbook.pdf -> ../../../store/aa11bb22cc33__...
```

Every document has one home: a folder in the store holding the document and
whatever you keep beside it. **That folder is the durable thing** — it is what
gets backed up, what re-tagging renames, and what removal deletes.

`tree/` is a view and nothing else: delete it and `sortyourpaperya tree` rebuilds it
exactly. Each document appears there as a single link to its store folder, so
opening one from a category takes you straight to the document and its notes.

Only the category folders are real, and the tree is neither backed up nor
preserved across a rebuild-from-scratch. So `sortyourpaperya tree` reports any file it
finds living there and tells you to move it into the document's folder. It never
deletes it — that is not this tool's call.

The store filename is `<id>__<Tag>__<Tag>.pdf`. The id is permanent and the tags
are not, so **re-tagging a paper is a rename plus a moved link** — no file is
ever copied and nothing has to be found again. Tags are sanitized so no tag can
contain `__`, which keeps the name unambiguous to parse.

Links are named from whichever of author, year, and title are known —
`vaswani_2017_attention-is-all-you-need`, or `vaswani_attention…` when the year
is missing, or `attention…` when only the title is. A document with neither an
author nor a title falls back to the store name, since a bare year names
nothing. A long title is cut between words rather than inside one, so a name
never trails off mid-word.

Because those names are derived, changing how they are derived leaves existing
files spelled the old way. `sortyourpaperya migrate-store` renames them to match. They are relative, so
the whole library can be moved without breaking.

**DuckDB is the source of truth.** Filenames and the links are projections of
it, which is why `sortyourpaperya tree` can discard the links and rebuild them exactly, and
why a tag list too long for a filename loses nothing. Papers are keyed by a hash of
their contents, so re-running costs nothing and the same paper arriving twice
under different names is recognised.

Expanding the schema means appending to `_MIGRATIONS` in `db.py`; anything not
worth a column yet goes in `paper_attributes` as a key/value pair.

`bibs/` is durable in the same way the store is — hand-made, derivable from
nothing — so `sortyourpaperya backup` copies it too.

## Scanned documents

A PDF with no text layer opens fine and yields nothing to read. Its pages are
rendered with `pdftoppm` and handed to the model, which writes plain text
standing in for the text the document does not carry — the title, the authors,
the date, and a short description of what it covers.

That text then goes through the ordinary labelling call, so a scan is batched,
steered, and named exactly like any other document. It costs one extra request
per scanned document, and `from_page_images` records which documents were read
this way, since their metadata is a model's reading of a picture rather than the
document's own words.

Needs poppler (`brew install poppler`), the same dependency the Rust pipeline
already has. Without it, a scan is reported as a failure naming what to install.

launchd gives an agent a bare `PATH` that does not include Homebrew, so the
service is installed with poppler's directory added explicitly. Without that,
scans fail only under the service while working by hand — install warns if
`pdftoppm` cannot be found.

## Naming a document

Nobody remembers `78c64b3b8ef6`. Every command that takes a document — `retag`,
`note`, `remove` — also takes words, matched against the same things `sortyourpaperya find`
searches: ids, titles, original filenames, years, tags, authors, and keywords.

```bash
sortyourpaperya note kahn --path
sortyourpaperya retag "successor representations" "Cognitive Science/Computation"
```

What a word resolved to is printed **on stderr**, so `$(sortyourpaperya note kahn --path)`
still yields nothing but the path.

An exact id is never searched for, so a document can always be named
unambiguously — even one whose id happens to appear in another document's
keywords.

When several documents match, `fzf` opens on them if it is installed and there
is a terminal to draw on; the id is carried on each line but hidden from what
you see and type against. Without a picker, the matches are printed and nothing
is done:

```
error: 'psychology' matches 3 documents:
  4d402aa8e499  Psychology / Research Methods   Experimental Design and Analysis
  689c4699c74c  Psychology / Research Methods   PSY 389: Advanced Methods
  78c64b3b8ef6  Psychology / Research Methods   Trial-by-trial learning of …

add a word to narrow it, or name one by its id.
```

`sortyourpaperya remove --yes` is the one exception: it wants an exact id and refuses a
word. The confirmation is what shows you which document a word found, and with
`--yes` there is no confirmation — while which document a word matches changes
as the library grows.

## When a document is filed wrongly

```bash
sortyourpaperya retag <id> "Cognitive Science/Computational Modelling"   # your suggestion
sortyourpaperya retag <id>                                               # no suggestion
sortyourpaperya retag <id> "Cognitive Science/Modelling" --exact         # written as typed
```

Steering is what makes a second utility bill join the first, and it is also how
a document ends up somewhere wrong: a paper on computational cognitive science
joins `Psychology/Research Methods` because the library holds two
research-methods documents and nothing closer.

**A category you type is a suggestion, not the answer.** The model is asked
where the document belongs and told what you proposed, so it can deepen the path
or return the one the library already uses for that — which is what stops a
re-tag opening `Systems/Database Systems` beside the `Systems/Databases` already
there. You know roughly where the document goes; the model is the one that has
read every path in use. Leave the category off and it chooses freely.

`--exact` writes what you typed and asks nothing. It costs no request and opens
no prompt, so it is the form a script or an agent can use, and the one that
still works with no key, no network, or a spent budget.

A request takes seconds, so `retag` shows a clock while it waits —
`asking the model  4s`, redrawn in place and rubbed out before the answer
prints. It goes to stderr and only when there is a terminal to draw on, so a
pipeline reads clean output and a log file does not collect one line per tick.

Either way it asks before writing:

```
78c64b3b8ef6  Trial-by-trial learning of successor representations in human behavior
  now:        Psychology / Research Methods

suggestion 1: Cognitive Science / Computational Modelling
  keywords:   successor representations, temporal difference learning, …
  proposed:   Cognitive Science/Modelling

[a]ccept, [s]teer, [r]egenerate, [c]ancel [a]:
```

`r` asks again, and each round is told every category already turned down — so
the model has to reconsider rather than reword. Without that the inputs would be
identical each time and the answer would be too.

`s` is for when refusing is not enough. It asks for a sentence — "it is about
the maths, not the clinic", "file it near the tax papers" — and the next round
is asked under it:

```
[a]ccept, [s]teer, [r]egenerate, [c]ancel [a]: s
  what is it about, or where should it go?: it is about the maths, not the clinic

suggestion 2: Mathematics / Probability
  keywords:   markov decision processes, temporal difference learning, …
  asked for:  it is about the maths, not the clinic
```

You are the one who has read the document, so what you say outranks everything
else in the prompt, the rejected list included — a steer that walks back a path
you turned down two rounds ago is allowed to. Saying it again replaces it
rather than piling up; an empty answer costs nothing and brings the menu back.
There is no cap on how many times you may ask; each one is a request, numbered
on screen so the count is visible, and the daily ceiling is what bounds it.

Accepting replaces the tags **and** the keywords, in one transaction, since
taking the model's category and keeping its old keywords would describe the
document as two things at once. A re-tag you type yourself leaves the keywords
alone. Title, authors, and year are never touched: they name the link, and may
have been corrected by hand.

The question the model is asked is not the one ingest asks. Ingest is told to
*prefer* an existing path, which is what misfiled the document; here the
existing paths are context to weigh, and opening a new one is a valid answer.
What it reads is the library's own record — title, authors, keywords — followed
by the document's first pages, so a scan with no text layer and a document whose
file has gone missing both still get an answer, with no extra request.

Nothing is written until you accept, and the database is let go before the first
request: the exchange waits on a person, and holding the write lock across that
would stop the watcher.

## Reading a document

```bash
sortyourpaperya read kahn                  # the whole thing, on stdout
sortyourpaperya read kahn --pages 1        # just the first page
sortyourpaperya read kahn --pages 4-9      # a range
sortyourpaperya read kahn --pages 10-      # the rest of it, however long
```

To find the place in a long one:

```bash
sortyourpaperya read zorich --bookmarks             # its table of contents, with pages
sortyourpaperya read zorich --search "Lagrange"     # the pages that say it, and how
```

`--search` is for words as they are written, on every page that has them;
[`search`](#reading-the-library-from-a-program) is for meaning, across the library. The first
search of a 700-page book takes some ten seconds, and the text is then kept in
the state folder, for the last twenty documents searched.

The text goes to stdout and nothing else does, so it pipes and substitutes.
What was read — which pages, out of how many — goes to stderr, because a
reader who got pages 1 to 5 of 300 should not have to work that out.

A range past the end is clipped rather than refused: `--pages 10-` means the
rest whatever its length. A *first* page past the end is an error, since an
empty answer would read as a document with nothing in it.

Layout is kept as the page has it, which is the difference between this and
what ingest reads. Ingest collapses the first pages to one line because a
request pays by the character; a reader wants the lines the document has.
Nothing is sent anywhere and nothing is spent: this is `pypdf` on a local file.

A scan has no text to extract. Where ingest has already paid to have its pages
read, that reading is printed instead and stderr says so — it is the document's
own words in one case and a model's reading of a picture in the other, and
nothing downstream can tell them apart afterwards. A scan nobody has read yet
says so, and says that `sortyourpaperya ingest` is what reads one.

Only what the text layer holds. OCR and figures are not done here.

## The library in the browser

```bash
./python/scripts/sortyourpaperya-service web install   # once: keep the page running
sypy web                                               # open it
```

`pick`, as a page. It opens as a search bar and nothing else: type, and what
matches is listed below it, to be sorted and filtered from the same bar. Enter
with nothing typed lists everything, and Escape or the × goes back to the bar.
Clicking a document pushes it in over the list, where it can be read and
[passages selected for an agent](#reading-with-an-agent); the back button,
Escape, or the browser's own back returns to the same place in the list. The (i)
button beside an open document shows what the library knows about it, and its
tags and notes. The pencils beside its category and its keywords change them
there: what the library already uses is suggested as you type, several keywords
can be pasted at once with commas between, and nothing is changed before Save.
Notes are shown as markdown with maths (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`).

**Several documents can be open in the one page**, each in a tab: the + beside
the title finds another to add, and **Read** opens all the ticked ones. An agent
asked about a passage is told of the others too. They are in the page's address,
so a reload keeps them, and the browser's forward brings them back after
returning to the list.

Search is `find`'s: every word has to match somewhere, in the title, an author,
a keyword, a category, the year, the file name, or the id. Choosing the same
sort again turns it round.

Tick documents to act on them together, or shift-click for a run of them:

- **Read** opens them here, in tabs of one page.
- **Open** hands each to whatever the desktop uses for it.
- **Move** puts them in the category you type or choose. **Ask the model**
  takes what you typed as a hint instead and moves each where the model says,
  one request a document. It is the watcher that asks, since the stored key is
  the watcher's to read.
- **Delete** removes the file, its notes, and its record, after naming them.

`j`/`k` or the arrows move, Enter or `l` opens, and space ticks, as in `pick`.
`O`, which runs a command you type, is left to the terminal: a page that runs
commands is not worth what it risks.

**It is a service of its own**, `sortyourpaperya-web`, beside the watcher and
not part of it: `sortyourpaperya-service web status`, `logs`, and `uninstall`
are its own too. It starts at login and is always at `http://127.0.0.1:7979/`,
so it can be bookmarked. Run `web install` again after updating, to restart it
on the new code. `sypy web --serve` runs one in a terminal instead; beside the
service it needs a `--port` of its own, to show another library for a while.

The page holds nothing open. It looks at the library's date every three seconds
and reads it again only when that has changed, so what the watcher files, or a
command moves, shows up by itself; and what is done in the page is done by the
watcher when one is running, as with every command.

Unless [shared](#on-a-phone-or-another-computer), it answers on this machine
only, and always only to a browser that `sypy web` has let
in. That opens an address which works once, and the browser then remembers; one
that has not been let in is told which command to run. On Linux the address also
works only for a program of your own, since others can read it off the browser's
command line.

### On a phone or another computer

```bash
./python/scripts/sortyourpaperya-service web install --share tailscale  # or lan, or both
sypy web --link                                    # an address and a QR code
```

`--link` prints an address for each network the page is shared with. It lets one
browser in, once, within ten minutes, and that browser is remembered from then
on at the plain address. What is selected on the device is what an agent on this
machine is given. **Open** is not offered there, since it would open the
document here; everything else is, deleting included, so let in only your own.

- **Tailscale** is the one to prefer: it encrypts what passes, and works away
  from home. Nothing is changed in Tailscale's own settings, and the page is not
  on the internet.
- **`lan`** is plain HTTP. Anyone able to listen in on that network can read the
  documents, and take the token that lets a browser in. It means whichever
  private network the machine is on, so not for a laptop that travels. A
  firewall has to let port 7979 in: with ufw,
  `sudo ufw allow from 192.168.0.0/16 to any port 7979 proto tcp`.

`web install` without `--share` takes it back. That leaves the browsers let in
before with a token that works again if you share it later; to lock out every
browser, remove `~/.local/state/sortyourpaperya/web.json` and run `web install`
again. `sypy reader` with no library page running stays on this machine.

## Reading with an agent

```bash
sortyourpaperya reader <id>               # opens in the browser, and returns
sortyourpaperya find "source traces" --reader  # search, choose, and open it
sortyourpaperya reader <id> --no-browser  # print the address instead
sortyourpaperya reader <id> --foreground  # serve from this terminal, until ctrl-c
```

Shows the PDF, to select passages in. The asking happens in the agent you
already have open: whatever is selected in the page is what it is given when you
say "this". There are two ways to connect one, and either is enough.

**A skill**, for an agent that can run commands. `wire` links `syp-selection`
into `~/.claude/skills`; in Claude Code, select a passage and then

```
/syp-selection why does this need the inverse?
```

Asking about "this passage" without the slash works too, once the agent reaches
for the skill by itself.

**MCP tools**, for an agent that has no shell, or if you prefer them:

```bash
claude mcp add --scope user sypy -- sypy mcp
```

They are `get_selection`, `read_pages`, `search_paper` and `read_bookmarks` (of
the paper, or of one open beside it), and `save_answer`. Any MCP client takes
the same command, `sypy mcp`, over stdio.

Underneath both is a command, for anything else:

```bash
sypy selection           # the passage, its page, its document, how long ago
sypy selection --json
sypy selection --save <selection id> --question "..." < answer.md
```

The latest selection counts, in whichever open reader it was made. It outlasts
the page, so a passage can be asked about after the tab is closed, and the ×
in the page clears it. The bar at the foot of the page shows what an agent will
be given.

**The passage does not come alone.** With it the agent is given the text of the
page it is on, and the paper's outline if there is an `outline.md` among its
notes (which `/syp-extract-paper` makes), less the bibliography, to tell where
else to look. Other pages it reads for itself. Both are read from the document
when the agent asks, so nothing is sent or indexed by selecting.

**Fit** in the bar has three presets: *Page* shows the whole of one, *Width* fills
the window with it, and *Document* fills the window with its text, leaving the
margins off the sides (a scan has no text to go by, and gets its width). It holds
as the window changes, until + or −, and the next document opens the same way.
Vim's keys move about: `j` and `k` down and up, `h` and `l` sideways when the
page is wider than the window, Ctrl+D and Ctrl+U half a screen.

**A document opens where it was left.** The page last read is kept by the server
(`pages.json` in the state directory), so a refresh, another browser and another
device all go to it, whoever read last. The exact spot on that page is kept by
each browser for itself, as is, in the address, which tab is in front.

**A long one can be read as a textbook**: the book button in the bar, or `b`. Its
bookmarks open beside it, with the section you are in marked, and a box that
searches the document (Ctrl+F goes there). The agent is then given the bookmarks
and the page you are at, for as long as it is the document in front, along with any passage, *whether or not anything is
selected*, so "what is this section for?" can be asked as it is; and it looks
the rest up as below. The library page remembers which documents you read so.
Many PDFs carry no bookmarks, and those can still be searched.

**Papers open in tabs beside it come along**, in the library page: the agent is
given the title, id and file of each, so "does the other paper agree?" can be
asked of a passage in this one. Opening or closing a tab after selecting changes
that as well. The passage is still one, the last selected in any tab.

**Answers are kept** in the document's folder as `reading-<date>-<time>.md`, one
note for each time the reader was opened (in the library page, for each sitting:
half an hour away starts another), with the passage, page, question, and
answer. The agent writes them, because the skill and the tools ask it to: tell
it not to and it will not. They are ordinary notes, so they are backed up, found
by `search`, and deleted with the document — and once there are several,
`sortyourpaperya note <id>` asks which you mean.

A scan has no text to select. The agent is your own and has whatever tools you
gave it, so treat a PDF from a stranger as you would any other file you point it
at.

While [the library page](#the-library-in-the-browser) is running, all of these
open the document there. The rest of this is what happens without it, or with
`--port`, `--no-browser` or `--foreground`.

`v` in `sypy pick` opens the reader too, in the tree or after `z`. However it is
started, **it runs in the background** and gives the terminal back once the page
is up. It quits about 15 seconds after its page is closed, or after two minutes
if the page was never opened. `--foreground` holds the terminal and serves until
ctrl-c instead, even with no page open. The page is served on `127.0.0.1` only,
needs the token in the address, and loads nothing from the network.

## Notes

```bash
sortyourpaperya note <id>              # the document's only note, or a new notes.md
sortyourpaperya note <id> reading-log  # a note by name; a bare word is markdown
sortyourpaperya note <id> extracted.json
```

A note is **any markdown or JSON file in the document's folder** — the name is
yours, and `notes.md` is only what you get when you ask for a note and say
nothing else. A markdown note is created with the title as a heading, a JSON one
as `{}`; nothing else is a note, so `notes.txt` is refused rather than quietly
renamed. With no `$EDITOR` set the command prints the path instead, so
`$(sortyourpaperya note <id>)` composes.

Naming one is only needed once there is more than one. A document with a single
note opens it whatever it is called, and a document with several lists them
rather than picking, because the wrong pick is written into by a caller that
asked for "the" notes.

Notes are just files in the folder, so anything else you put there — figures,
supplements, a scanned appendix — gets the same treatment, minus being reported
as a note. All of it is backed up with the document, follows it through a
re-tag, and is deleted with it, which is why `sortyourpaperya remove` asks first.

## Bibliographies

A library keeps the papers you cite; `bib` keeps what you cite them in. One
bibliography per manuscript, under `bibs/<slug>/`:

```bash
sortyourpaperya bib init "PhD Thesis"                       # bibs/phd-thesis/
sortyourpaperya bib add --lib phd-thesis --cite 5112ee75ddcf
```

`--link` puts a link to the whole bibliography folder in the directory you ran
the command from, which is how a manuscript reaches all of it through one name:

```bash
cd ~/papers/thesis
sortyourpaperya bib init "PhD Thesis" --link      # ./thesis -> <library>/bibs/phd-thesis
```

```latex
\addbibresource{thesis/references.bib}
```

It works on `bib add` too, so a bibliography started elsewhere is reached from
here without going and finding it. The link is absolute, unlike the tree's,
which are relative so the library can be moved as a whole: here the two ends
are independent trees that move for unrelated reasons, and a relative link is
the one that breaks when either does. Nothing already in the way is replaced —
deciding a file someone else put there is stale is not this tool's call.

Leave off `--lib`, `--cite`, or both and you are asked, with the bibliographies
listed and the first offered as the default — so a library with one takes a
keystroke, and a library with several cannot have the wrong one picked for it.
A bibliography answers to its slug or to its id, so a script that recorded the
id keeps working across a rename.

Each one holds two files:

```toml
# bibs/phd-thesis/bib.toml — the record, and the one you edit
id = "add9918a7e03"
slug = "phd-thesis"
name = "PhD Thesis"

[[source]]
key = "vaswani2017attention"
type = "article"
file_id = "5112ee75ddcf"
title = "Attention Is All You Need"
author = ["Ashish Vaswani", "Noam Shazeer"]
year = 2017
doi = "10.48550/arXiv.1706.03762"
journal = "NeurIPS"
```

```bibtex
% bibs/phd-thesis/references.bib — generated from it, and the one LaTeX reads
@article{vaswani2017attention,
  title = {{Attention Is All You Need}},
  author = {Ashish Vaswani and Noam Shazeer},
  year = {2017},
  doi = {10.48550/arXiv.1706.03762},
  journal = {NeurIPS},
}
```

**The TOML is the source of truth and the `.bib` is a projection of it**, the
same way the database is the truth behind the store's filenames. So a field the
library never knew — a page range, a corrected title, a source that is not in
the library at all — is added by editing `bib.toml` and running
`sortyourpaperya bib build`. Nothing you write into `references.bib` survives
the next write; the file says so in its own header.

Every key in a `[[source]]` table except `key`, `type`, `file_id`, and
`added_at_ms` is a BibTeX field, carried through as written, so the record can
hold a field this tool has never heard of.

Title, authors, and year come from the library's own columns. Everything else
comes from the document's attributes, so this is what `sortyourpaperya attr`
is for:

```bash
sortyourpaperya attr 5112ee75ddcf doi 10.48550/arXiv.1706.03762
sortyourpaperya attr 5112ee75ddcf journal NeurIPS
```

Only attribute keys that name a BibTeX field are carried across — `doi`,
`journal`, `booktitle`, `publisher`, `volume`, `pages`, `url` and the rest — so
a verdict or a reading date kept on the same document stays out of the
bibliography. The entry type follows from what is there: a `journal` makes it
an `@article`, a `booktitle` an `@inproceedings`, a `school` a `@phdthesis`,
and nothing at all leaves it `@misc`, since a document filed by this tool is
not assumed to be a paper. `--type` overrules all of it.

The citation key is `vaswani2017attention` — surname, year, and the first word
of the title that names something, which is the spelling nearly every reference
manager produces and so the one you will guess at when typing `\cite{`. Two
papers by the same author in the same year get `…attention` and `…attentionb`,
the way BibTeX itself answers a collision. `--key` names one outright, and is
told if the name was taken.

Citing a document twice does nothing: a source records the `file_id` it came
from, so the second `bib add` reports the key it already has.

TeX's special characters are escaped on the way into the `.bib` and left alone
in the record, so a title carrying `&`, `%`, or `_` is text in both. Titles are
double-braced, because a BibTeX style will otherwise lowercase a title that was
already capitalized the way its authors capitalized it.

A document with no author — a bill, a manual — draws
`Warning--to sort, need author or key` from classic BibTeX under a style that
sorts by author, and is sorted first. The entry is written and the run
succeeds; it is what citing an authorless document costs, and `biblatex` does
not mind at all.

### Books, which you write alongside

A cited **book** is linked into the bibliography as well as written into it:

```
bibs/phd-thesis/
  knuth_1984/
    knuth_1984_the-texbook.pdf -> ../../../store/aa11bb22cc33__Reference/
```

A paper is read once and cited; a book you go back to, and to a chapter at a
time, so it is the one worth having at hand — and because it lives inside the
bibliography, the one `--link` carries it along to the manuscript.

The folder is named for the author and year, the way a shelf is arranged. A
second book by the same author in the same year adds its title —
`knuth_1984_concrete-mathematics` — and a third that matches on that too is
refused, because at that point nothing in the record tells them apart and one
folder would quietly hold both. A book with no author is filed under its
citation key, which is unique within a bibliography and so cannot collide.

The link points at the document's folder in the store, exactly as the tree's
links do, so opening it lands on the book and on whatever is kept beside it.
Only `@book` is shelved; `--type book` is how you say a document is one.

### Which bibliographies cite a document

```bash
sortyourpaperya cited vaswani
```

```
phd-thesis                vaswani2017attention
review-2026               vaswani2017attention
```

The question `bib add` answers in one direction, asked in the other: not what
this manuscript cites, but where you have already used this. Every `find --json`
and `list --json` record carries the same thing as `cited_by`, and
`sortyourpaperya remove` names it before asking to confirm — a citation survives
the document being deleted and keeps working, since it is a claim about a paper
and not about a file you hold, but it stops leading anywhere, and that is worth
knowing while the choice is still open.

**Nothing is stored to answer this.** Each bibliography's record already names
the `file_id` it cites, so the answer is those records read backwards. A stored
index would be a third thing to keep in step with the record and the `.bib`, and
would be wrong for exactly as long as it took someone to notice; this cannot
disagree with the record because it *is* the record, and a hand-edited
`bib.toml` is answered correctly the moment it is saved, with nothing to
rebuild. A page of records reads the bibliographies once, not once per row.

A source with no `file_id` — a book cited by hand, something not in this library
— cites no document here and appears nowhere in the answer.

### A reading list: what to read first, and why

```bash
sortyourpaperya bib reading --lib thesis --agent < list.json   # an agent ranks what it cites
sortyourpaperya bib reading --lib thesis                       # walk it: enter why, o open, x read
sortyourpaperya bib reading --lib thesis --json                # ...or print it for a program
```

An agent ranks what a bibliography cites and hands the list over as JSON: a
one-line `rationale` per item and the `chain_of_thought` that put it there, as
steps the list numbers when it shows them. A `chain_of_thought` at the top says
how the list as a whole was ordered.

```json
{"chain_of_thought": ["foundations before extensions"],
 "items": [{"cite": "vaswani2017attention", "rank": 1,
            "rationale": "defines the architecture the rest modify",
            "chain_of_thought": ["every later source cites it", "short and self-contained"]}]}
```

`cite` is a citation key or a `file_id` the bibliography already cites, matched
exactly; `rank` may be left off and is then the position. A list with one bad
item is refused whole. Each `--agent` replaces the list — a ranking is a
judgement about all of it — but what you have marked read is kept. It is stored
as `bibs/<slug>/reading.toml`, not JSON, so it is not mistaken for a note.

### Notes on the manuscript, and on what it cites

```bash
sortyourpaperya bib note --lib thesis --path                    # about the manuscript
sortyourpaperya bib note outline --lib thesis --path            # ...a note by name
sortyourpaperya bib note --lib thesis --cite vaswani --path     # about one cited source
sortyourpaperya bib note ch3 --lib thesis --cite vaswani --path # ...a second one
```

Same rules as a document's notes: any markdown or JSON file is one, a bare word
means markdown, and a bibliography with several notes lists them rather than
guessing which you meant.

A note on a cited source is `notes/<key>.md`, named by the citation key, and a
second is `notes/<key>-<name>.md`. Every one carries the key because they share
a folder — an `outline.md` in there would say nothing about whose outline it is.

**This is deliberately not `sortyourpaperya note <id>`.** That note describes
the document and is shared by every bibliography citing it; this one is what
the document does for *this* manuscript — why it is in chapter 3, which claim
it supports, what you disagree with. The two do not belong in one file, and a
document dropped from one manuscript should not take the other's notes with it.

`--cite` takes a citation key as well as a document. The key is tried first and
exactly, so notes can still be opened on a source whose document has since left
the library: the bibliography still cites it, and what you wrote is still worth
reading.

## Reading the library from a program

`sortyourpaperya find` searches everything a document is described by — its id, title,
original filename, year, tags, authors, and keywords. Every word has to match
somewhere, so a second word narrows rather than widens.

```bash
sortyourpaperya find "vaswani attention" --json
```

`find` shows 20 matches by default and says on stderr when more matched, since
a cap that says nothing reads as the whole answer; `--limit 0` lifts it.

`--json`, on `find` and on `list`, prints records instead of a table. Each
carries the absolute path to the document, its folder, and every note beside it,
because a result whose file the caller cannot open is only half an answer, and a
note it cannot find is one it will write a second copy of, along with when
it was filed, how large it is, how many pages were read, and its attributes.

`--sort` orders both: `id` (the default — a hash, so arbitrary but stable),
`recent`, `updated`, `title`, `year`, `size`. Without it there is no order to
read an answer out of, so "the three most recent" is not a question the library
could be asked.

`sortyourpaperya search` answers the other question — what a document *says* —
and answers it by meaning, so "learning from reward" finds the paper that only
ever says "reinforcement". It looks through the text of every document and every
note beside one, and shows each document's closest passage with its page (or the
note it is in).

```bash
sortyourpaperya index                                  # once, to embed what is already filed
sortyourpaperya search "prediction error in dopamine" --json
```

Text is cut into overlapping chunks of about 200 words and embedded with the
OpenAI embeddings API (`text-embedding-3-small`; `SYP_EMBEDDING_MODEL` changes
it). The vectors live in the library's DuckDB beside everything else and are
compared in full on each search — no extension, no second store, a few
milliseconds for a library of tens of thousands of chunks. A document is
embedded once per content and a note once per edit, so `index` over an unchanged
library sends nothing, and the watcher runs it after every pass that filed
something — beside its filing, not in front of it, so a long first index does
not hold up the inbox. Each request counts against the embedding budget. Notes
edited between filings are picked up by the next pass, or by `index` now. A
document that cannot be indexed — a PDF that will not parse, a scan with no
reading yet, a file missing from the store — is reported once and then left
alone until that changes. A pass that loses the network or runs out of budget
stops rather than failing every remaining source one request at a time.

`sortyourpaperya categories` lists every category path in use with a count under each. It
is what a re-tag should be decided from, and the alternative was listing the
whole library and grouping it by hand.

`sortyourpaperya attr <id> [key] [value]` reads and writes free key/value pairs on a
document — a DOI, a venue, a verdict, the day it was read. They live in the
database beside the document's own labels and are not part of what ingest
writes, so a rescan, a re-tag, and a re-ingest of the same document all leave
them alone; only removing the document removes them. `--unset` forgets one.
They come back in every `--json` record under `attributes`.

`sortyourpaperya sql "<statement>"` is the rest of the database, for what no command
reports: `stored_mtime_ms`, `content_hash`, and the `page_text` in
`model_answers` — the text already extracted from each document, which a reader
would otherwise re-parse the PDF to get. Only a single reading statement is
accepted (`SELECT`, `WITH`, `FROM`, `TABLE`, `VALUES`, `DESCRIBE`, `SUMMARIZE`,
`SHOW`); anything else is refused before it reaches the database. That is a
guard against a query written to count documents deleting them, not a
permission boundary — whoever can run it can already read the file.

Opening `papers.duckdb` directly is not an alternative. DuckDB allows one
process, and refuses a second connection even read-only, so it works only while
no watcher is running.

`sortyourpaperya note <id> [name] --path` prints where the note lives — creating it if it
does not exist — and stops, for a caller that means to write it itself. Without
`--path` the command opens `$EDITOR`, which a program that cannot drive one
would be left holding open. A caller writing its own file should name it, since
a bare `sortyourpaperya note` refuses to choose once a document has several.

`skills/sortyourpaperya/` is an agent skill over all of it — what to run to find a document, how to read and annotate
it, and which commands cost money or delete things and so are not to be run to
answer a question. `./install.sh` links it into `~/.claude/skills`, alongside
putting `sortyourpaperya` on PATH: a skill an agent cannot find is no more use than a
command that is not on PATH. It is a symlink into the project, so editing it
takes effect without reinstalling.

The link is only made into a skills directory whose parent already exists.
A machine with no `~/.claude` will never read a skill put there, and inventing
another tool's config folder to hold one is litter — so the install says how to
place it instead. `SORTYOURPAPERYA_SKILLS_DIR` names the directory for anything that is not
Claude Code, and is taken at its word.

## When the two halves disagree

```bash
sortyourpaperya fsck            # what is wrong
sortyourpaperya fsck --adopt    # bring orphaned folders back in
```

Filing puts a document's file down before writing its row, so that an
interruption leaves a folder nothing points at rather than a row pointing at
nothing. That is the better half to be left holding, but only because `fsck`
can find it: an unclaimed folder is otherwise absent from `list`, from the tree,
from de-duplication, and from `remove` — and under `--mode move` it is the only
copy of the document.

`--adopt` gives such a folder a row. The id and tags come back from its name and
the hash from its bytes; title, authors, and year do not, because they only ever
lived in the database. Re-ingesting does **not** heal an orphan — ids are minted
fresh, so it just files a second copy.

## The same paper in two files

The content hash stops the same *file* being filed twice. It cannot see the
preprint and the journal version, a copy with a download stamp on every page, or
the paper that came once from a colleague and once from the publisher — different
bytes, the same words. `dupes` looks at the words:

```bash
sortyourpaperya dupes               # pairs overlapping by 80% or more
sortyourpaperya dupes --min 95      # ...a stricter bar
sortyourpaperya dupes --json        # ...as records, with each side's path and notes
sortyourpaperya dedupe              # choose which of each pair to keep
```

Each document's text is cut into overlapping five-word runs, the runs are hashed,
and a fixed quarter of the hashes is kept: those divisible by four, so a run two
documents share is kept in both or in neither. Overlap is the share of the
*smaller* document's runs that the larger one also holds, so a preprint wholly
inside its journal version scores near 100% even though the journal version has
pages the preprint does not; both directions are shown, and a low reverse figure
is the sign of containment rather than a copy — a syllabus attached inside a
request form, say. Runs held by more than fifty documents are a licence line or a
publisher's footer and are not counted.

Fingerprints are kept in the database by content hash, so a document is read once.
The first `dupes` on an existing library reads every document — the first hundred
pages of each, across every core: about 45 seconds for 650 documents — and every
run after reads only what is new. Ingest fingerprints what it files, and says
when a new document looks like one the library already holds (or another in the
same pass); it files it anyway, since a preprint and its journal version may both
be wanted, and the watcher logs the same line.

`dedupe` shows each pair side by side — category, size, when it was filed, its
notes, and what cites it — and asks which to keep. The other is removed as
`remove` would remove it, except that its notes are first moved beside the kept
copy (renamed `<note>-from-<id>` if the name is taken), and a bibliography citing
it is pointed at the kept copy under the same key — or, if it already cites the
kept copy, keeps the old key as a hand entry. It is interactive only;
a script reads `dupes --json` and runs `remove <id> --yes` on what it decides.

A scan has no text of its own; its fingerprint comes from what the model read
off its pages at ingest, and a scan with no such reading is listed as not
compared.

## Editing a stored file

Annotating or re-saving a file in the store keeps its name but changes its
bytes, which makes the recorded hash stale. That matters because the hash is how
the library recognises a document it already holds: left stale, the edited copy
arriving in a watched folder later would be ingested a second time.

Every ingest reconciles the store before deciding what is already known, so
this is handled without anyone remembering to do it — including under the
watcher. It compares each stored file's size and mtime against what was recorded
and only reads the ones that moved, so a quiet library costs one stat per
document rather than a full re-read. Changed files get a fresh hash; a file that
vanished is reported rather than silently dropped. A store that cannot be read is
reported and stepped over, because failing to reconcile risks a duplicate while
refusing to run files nothing at all.

`sortyourpaperya scan` runs the same reconciliation on its own, for checking a library
without ingesting into it.

## Installing

```bash
./install.sh              # macOS or Linux
./install.sh --check      # what is missing, changing nothing
./install.sh --service    # ...and run the watcher in the background
./install.sh --web        # ...and keep the library's page running (`sypy web`)
./install.sh --uninstall  # take it back off
```

It finds a Python 3.11 or newer — trying `python3.14` down to `python3`, since
a distribution's `python3` is often older than the newest it also ships —
builds a virtualenv inside the project, links the command into `~/.local/bin`
under both its names — `sortyourpaperya` and the short `sypy`, which run the
same thing — and links the agent skill into
`~/.claude/skills`. Nothing is written outside the project, those two
directories, and (with `--service` or `--web`) the supervisor's config — and the last two
get a symlink each.

Two prerequisites are checked by name rather than left to fail obscurely later:
Debian and its derivatives ship `venv` as a separate package, so a working
`python3` is not on its own enough; and `pdftoppm` is only needed for documents
with no text layer, so a missing one is a warning naming the package to install
rather than a refusal.

Override where things go with `SORTYOURPAPERYA_VENV_DIR`, `SORTYOURPAPERYA_BIN_DIR`, and
`SORTYOURPAPERYA_SKILLS_DIR`.

## Usage

Every command below is spelled `sortyourpaperya` in full. `sypy` is the same
command under a shorter name — both are installed, and the short one is what
you will actually type.

```bash

sortyourpaperya ingest --input ./inbox                 # preview: nothing is written
sortyourpaperya ingest --input ./inbox --mode copy     # copy in, leave the source alone
sortyourpaperya ingest --input ./inbox --mode move     # move in, draining the source
sortyourpaperya ingest --input ./paper.pdf --mode copy # or one document by name
sortyourpaperya watch  --input ./inbox --mode copy     # keep doing it as documents arrive

sortyourpaperya list                              # what the library holds
sortyourpaperya list --json                       # ...as records, for a program to read
sortyourpaperya list --sort recent                # id (default), recent, updated, title, year, size
sortyourpaperya find "attention 2017"             # by title, author, keyword, tag, year, or id
sortyourpaperya search "learning from reward"     # by meaning, in the text and the notes
sortyourpaperya index                             # embed what changed, for search
sortyourpaperya categories                        # every category in use, and how many are under it
sortyourpaperya read <id>                         # the document's text, on stdout
sortyourpaperya read <id> --pages 1-5             # ...a range of it
sortyourpaperya attr <id>                         # free key/value pairs kept on a document
sortyourpaperya attr <id> doi 10.1000/xyz         # ...set one; --unset forgets it
sortyourpaperya sql "SELECT ..."                  # the database directly, reading only
sortyourpaperya retag <id> "Systems/Databases"    # ask the model, taking that as your suggestion
sortyourpaperya retag <id> "Systems/Databases" --exact   # ...or write it as typed, asking nothing
sortyourpaperya note kahn                         # id or words: any command taking a document
sortyourpaperya reader <id>                       # read it in the browser, selecting passages for an agent
sortyourpaperya web                               # the whole library in the browser
sortyourpaperya note <id>                         # open this document's notes ($EDITOR)
sortyourpaperya note <id> reading-log             # ...a note by name; .md unless you say .json
sortyourpaperya note <id> --path                  # ...or just say where they are
sortyourpaperya bib init "PhD Thesis" --link      # start one, and link it into ./
sortyourpaperya bib add --lib thesis --cite <id>  # cite a document in it
sortyourpaperya bib note --lib thesis --path      # notes on the manuscript
sortyourpaperya bib note --lib thesis --cite <id> --path   # ...on one cited source
sortyourpaperya bib add                           # ...or be asked which, and which
sortyourpaperya bib build --lib thesis            # re-generate the .bib from bib.toml
sortyourpaperya bib reading --lib thesis          # its reading list; --agent writes one, --json prints it
sortyourpaperya bib list                          # every bibliography in the library
sortyourpaperya cited <id>                        # which bibliographies cite a document
sortyourpaperya remove <id>                       # delete link, folder, and record (asks first)
sortyourpaperya dupes                             # documents whose text overlaps; --min 90, --json
sortyourpaperya dedupe                            # ...walk through them and keep one of each pair
sortyourpaperya scan                              # refresh hashes of files edited in place
sortyourpaperya fsck [--adopt]                    # check the store and database agree
sortyourpaperya tree                              # rebuild the symlink tree from the database
sortyourpaperya backup <dir>                      # copy the store and the database, together
sortyourpaperya budget                            # what the last 24 hours cost at the API
sortyourpaperya cache [--forget]                  # model answers already paid for

./install.sh --uninstall               # remove the link
```

Nothing is written without `--mode`. Use `copy` for a folder you did not create
— a Downloads folder keeps its files and the library gets copies. Re-run `wire`
after changing dependencies.

`--input` takes a folder or a single PDF, so one document can be filed without
first putting it in a folder of its own and without the rest of the folder it
sits in coming along. Naming a file that is not a PDF, or a path that is not
there, is refused outright: the scan behind `--input` answers an unusable path
with an empty list — deliberately, since a folder deleted under a running
watcher must not take the service down — and that same silence would otherwise
answer a typo with "filed 0 document(s)", which reads as "nothing new here".

## The registry

One file says what this machine watches, at
`~/.config/sortyourpaperya/config.toml`:

```toml
default = "downloads"

[watch.downloads]
input   = "~/Downloads"
library = "~/Documents/sortyourpaperya-library"
mode    = "copy"
```

```bash
sortyourpaperya watches        # what is declared, and which are running
sortyourpaperya watch          # run the default watch
sortyourpaperya watch papers   # run a named one
```

With a registry, the other commands stop needing `--library`: it resolves
CLI > `SYP_OUTPUT` > the registry's default watch > `./sorted`. A single
declared watch is the default without saying so; past that, `default` has to
name one, because picking would be a guess.

Two watches sharing an input folder or a library are refused when the file is
read, naming both — so the mistake surfaces while it is being made rather than
hours later when the second watcher will not start.

Nothing needs the registry. Passing `--input` and `--library` still works, and a
missing file is an empty registry rather than an error.

## One watcher per folder

A watcher claims its input folder and its library before it starts, and refuses
if either is already claimed:

```
error: ~/Documents/sortyourpaperya-library is already being watched as the library of a
       watcher running as pid 63643
```

Two watchers sharing either folder would file the same document twice: each
decides what the library already holds before either writes, and the database
lock is not held across that gap. Claims are kept in `~/.local/state/sortyourpaperya`, not
in the folders themselves, so they work across libraries and leave no litter.

A claim whose owner is gone is taken over rather than respected, so a crash does
not lock a folder out. That is also what cleans up after `sortyourpaperya-service
uninstall`: stopping the agent sends `SIGTERM`, which does not run the release,
so the claims are left behind until the next watcher takes them over.

Who owns a claim is decided by an `flock` on the claim file, not by the pid
written inside it. A pid is not an identity — it gets reused — so a claim left by
a crashed watcher would otherwise name whatever process was handed that number
next, and reading liveness off it locks the folder out for as long as that
stranger lives. The kernel drops an `flock` when the holder dies, however it
dies. The pid is still recorded, because "already watched by pid 63643" is what
makes the refusal actionable, but nothing is decided from it.

`sortyourpaperya ingest` is not covered by this. Running one by hand while a watcher is
going can still file a document twice, because both check before either writes.

## Running it as a service

```bash
./install.sh --service                              # the registry's default watch

./python/scripts/sortyourpaperya-service install papers     # a named watch
./python/scripts/sortyourpaperya-service status
./python/scripts/sortyourpaperya-service logs
./python/scripts/sortyourpaperya-service uninstall
```

**launchd** on macOS, **systemd --user** on Linux. The two are written the way
each platform expects rather than one being emulated on the other: they differ
in where the unit lives, how it is loaded, what happens to its output, and
whether it survives logout.

It watches in copy mode, so the watched folder is indexed but never rearranged.
`SORTYOURPAPERYA_MODE=move` overrides that. Both units carry poppler's directory on `PATH`
explicitly — a service gets a bare one that includes neither Homebrew nor
`/usr/local`, and without it every scanned document fails under the service
while the same command works by hand.

Restarting is how a transient failure recovers, and both stop rather than spin
when it is not transient: launchd throttles, and the systemd unit gives up after
five starts in five minutes, leaving the reason in the journal. A restart is
cheap now in any case — the model's answers were banked before the file work,
so a pass that comes back does not buy them again.

On Linux a `--user` service stops when your last session ends. To keep it
running after logout, `loginctl enable-linger $USER`; the installer says so if
linger is off.

Logs go through a rotating handler — 2MB a file, three kept — so a service left
running for months cannot fill the disk: `~/Library/Logs/sortyourpaperya/sortyourpaperya.log` on
macOS, `~/.local/state/sortyourpaperya/logs/sortyourpaperya.log` on Linux. Every line carries a
timestamp, because the log is read hours later and often after a restart, and
every document that failed is named along with why: a full disk, an expired key,
and a corrupt PDF all read the same as "1 failed".

The supervisor's own capture of the process goes to `sortyourpaperya.crash.log` beside it
and holds only what logging never sees — a traceback from a crash.
`sortyourpaperya-service logs` shows the tail of both.

There is one watcher service, so installing for a different folder is refused rather
than silently replacing the running one; `uninstall` first. Reinstalling the
same folder is how configuration changes are picked up.

DuckDB allows one writing process at a time, so a running service could shut
every other command out. Three things stop it.

The watcher drops its lock whenever it is idle. A pass runs in phases, so
hashing, parsing, calling the model, and copying all happen with no connection
open and the database is visited in three short bursts between them. And a
command that still collides waits rather than failing, up to 30 seconds, past
which the problem is a stuck process rather than contention.

The phases are what keep this true as the library grows: the bursts are
proportional to the number of documents, not to the bytes being read. On twelve
4MB documents the share of a pass with the lock unavailable is 3%, against 66%
when the file work was done with the connection held.

`install.sh` delegates the virtualenv to `python/scripts/sortyourpaperya-path wire`,
which installs the dependencies from `requirements.lock` and then the package
itself in editable mode, so source edits take effect without reinstalling.

The lock is what stops two machines set up a week apart running different code,
which is what makes a break arriving with a dependency indistinguishable from
one arriving with a commit. Move it forward deliberately:

```bash
./python/scripts/sortyourpaperya-path relock    # re-resolve, then review the diff
```

It resolves in a throwaway virtualenv, so the test dependencies and whatever a
debugging session left behind stay out of it. Versions are pinned, not hashes:
it says what is installed, and does not try to prove the index handed over the
same bytes as last time. It refuses to replace a `sortyourpaperya` it did not create,
and `unwire` refuses to delete one, so an unrelated command of the same name
survives both; a skill of the same name someone else wrote survives the same
way, though as a warning rather than a refusal, since by then the command is
already installed. Override the locations with `SORTYOURPAPERYA_VENV_DIR`,
`SORTYOURPAPERYA_BIN_DIR`, and `SORTYOURPAPERYA_SKILLS_DIR`.

Without wiring, run it through the project directly:

```bash
uv run --project python sortyourpaperya ingest --input ./inbox
```

Running the tests needs the dev extras, which `wire` does not install:

```bash
python/.venv/bin/python -m pip install -e "python[dev]"
python/.venv/bin/python -m pytest
```

Every test is capped at 60 seconds by `pytest-timeout`, using the signal method
so it can interrupt a loop that never yields. Several tests drive the watcher,
and `asyncio.wait_for` cannot preempt a coroutine that stops awaiting — without
the cap, a change that removes an `await` from the watch loop spins at full CPU
until the machine is unusable.

Without `--input` the current directory is watched, and the library defaults to
`sorted` inside it.

## Configuration

Settings resolve CLI > environment > defaults, reusing the Rust pipeline's
`SYP_*` names so a folder set up for one reads the same to the other:
`SYP_INPUT`, `SYP_OUTPUT`, `SYP_RECURSIVE`, `SYP_MAX_FILE_SIZE_MB`,
`SYP_PAGE_CUTOFF`, `SYP_KEYWORD_BATCH_SIZE`, `SYP_LLM_MODEL`.

What it may spend, and how hard it tries:
`SYP_MAX_REQUESTS_PER_DAY`, `SYP_MAX_TOKENS_PER_DAY`, `SYP_LLM_MAX_RETRIES`,
`SYP_LLM_TIMEOUT_SECONDS`, `SYP_LABEL_CACHE_DAYS`.

Where it keeps what one invocation leaves for the next — watch claims and the
spend ledger — is `SORTYOURPAPERYA_STATE_DIR`, defaulting to `~/.local/state/sortyourpaperya`. The
registry is `SORTYOURPAPERYA_CONFIG_DIR`, and `SORTYOURPAPERYA_LOG_FILE` turns on the rotating log
(the service sets it; a second process rotating the same file can lose lines).

Inside the watcher the API key comes from the keychain first, then from
`OPENAI_API_KEY`,
`SYP_API_KEY`, or `OEPNAI_API_KEY`,
including from the repository-root `.env`. The third spelling is a typo this
repo's `.env` currently carries; it is accepted so the tool works as-is,
and the correct spelling wins when both are set.

## Is it working

```bash
sypy doctor              # the watcher and the model, in one command
sypy doctor --offline    # ...without the call that checks the key
```

Every check is one line saying `ok`, `warn`, or `FAIL`, and anything that
failed is repeated at the end as the command that fixes it. It exits non-zero
when something is wrong, so a script can gate on it.

It checks that `pdftoppm` is there (without it, documents with no text layer
fail and nothing else does), that each declared watch has a folder to watch and
a library to write to, and whether anything is actually running — separating
*stopped* from *a service is installed and yet nothing is running*, which is
the case worth catching: the folder looks watched and nothing has been filed
for a week. Then the model, and what the day's spend has left.

The key it asks the **watcher** about, because the watcher is what spends it and
the only process that can see it — including whether the API actually accepts
it, which the watcher checks on request, so an expired key is still caught. A watcher running without a key is a failure
worth shouting about — it will die on the first document it is handed. No watcher
running is only a warning: the stored key is not readable from here by design, so
"I cannot see one" says nothing about whether the service has one.

The API check lists models rather than labelling anything. That call is free,
so `doctor` never costs money; `--offline` skips it anyway. Checking only that
a key *exists* is the check that lulls you — an expired key looks exactly like
a working one until the first document.

## Picking several at once

```bash
sypy pick              # the whole library
sypy pick "attention"  # only what matches
sypy pick --fzf        # no tree: type at a flat list instead
```

A tree of the library's categories. `j`/`k` or the arrows move, `l` or Enter
opens a category and `h` closes it, and **space selects -- on a category,
everything beneath it**, which is the point: twenty-two keystrokes become one.
`q` or Escape leaves without doing anything.

Six things can be done to what is selected:

| Key | Does | Asks first |
|-----|------|------------|
| `o` | open each selected document in whatever the desktop uses for it | no |
| `v` | open each selected document in [`reader`](#reading-with-an-agent), to select passages for an agent | only for more than one |
| `O` | open with a command you type, the path piped in (`xargs -r zathura`); on a category, opens that branch's folder in `tree/` instead | the command |
| `r` | ask the model where each one belongs, taking what you type as a suggestion | the suggestion, then the request count |
| `R` | move everything selected to exactly the category you type | the category |
| `d` | delete what is selected | a confirmation naming what will go |

`R` asks for nothing more than the category, because typing one is already the
decision and a shelf moved by mistake is put back by typing the old one. It
costs nothing and asks nobody, which is why it stays the one that writes what
you meant.

`r` makes the same bargain `sortyourpaperya retag` does: what you type is where
you think it goes, and the model — which has read every path already in use —
deepens it or returns the existing path that means the same. Leave it blank and
it chooses freely. It confirms first, because it is one request per document and
that is the one thing here a keystroke cannot undo; afterwards it names where
each document went, since with `r` that is the answer rather than a receipt.

While it asks, the screen says so and counts — `asking the model  3/20  12s` —
because the wait lands immediately after a confirmation, which is the worst
possible moment for a screen to stop moving: you have just agreed to spend
something and are now watching nothing happen. The clock is drawn by the picker
itself and the request is what runs on a thread, since `rich` allows only one
live display and a spinner that has to own the terminal is no use to a screen
that already does.

Nothing is confirmed per document, unlike the command. `pick` applies down a
selection, and a four-way question per document is not a review — it is a key
people learn to press without reading. Every request is made before the write
lock is taken, so a selection of twenty does not hold it across twenty round
trips; a document whose request failed is one line in the result, not the screen
coming down with the rest of the work unstarted.

`d` asks, and its question names what will go and counts the rest rather than
scrolling -- a question you have to scroll is one people stop reading.

`O` is the only one that does something different when the cursor rests on a
category, because a category has no path to pipe into a command; the desktop
already knows what to do with a folder. The others act on the selection wherever
the cursor happens to be, rather than opening the several hundred documents
beneath a branch nobody asked for.

`z` swaps the tree for `fzf` when it is installed: the same operations
over a flat list you type at rather than walk, which is what you want when you
know the document's name and not its shelf -- the year, the authors, the
category and the title are all on the line, so `knuth 84` finds it. Tab selects
another, Enter takes
what is selected, and the operation is asked for afterwards by its key. It comes
back to the tree when fzf is done with, because finding something is not leaving
the picker; `--fzf` starts there and stays, and draws no tree at all.

It opens collapsed to the top level, so it stays readable as the library grows,
and it refuses when there is no terminal to draw on rather than failing obscurely
under cron or in a pipeline.

Deleting and retagging are the same `remove` and `retag` the commands do, routed
the same way -- the watcher performs them while it holds the write lock. Opening
takes the reading route instead, so it does not queue behind a filing pass. One
document refusing does not strand the rest; the result line says how many went
and which did not.

Each operation is an entry in `OPERATIONS` (`pick.py`), which is where the key
binding and the footer both come from, so adding one does not touch the drawing
half.

## The watcher, and what talks to it

While `sypy watch` runs it serves a Unix socket for its library, and the other
commands use it. It is not a separate process to start: the watcher already
holds the write connection, and `watchlock` already guarantees one per library,
which is what makes "the watcher for this library" a well-defined thing to
address rather than a race.

Three routes, by what a command needs:

| | with a watcher running | with none |
|---|---|---|
| **read** — `find` `list` `categories` `sql` `cited` `read` | direct, read-only; the watcher answers only while a pass holds the lock | direct |
| **change** — `attr` `remove` `retag` `fsck` `scan` `tree` `migrate-store` `cache` `backup` | the watcher makes the change | in-process, waiting for the lock as before |
| **spend** — `ingest` `index` `search` | the watcher does it, with its key | refused unless `OPENAI_API_KEY` is set for the run |

**Reads deliberately do not go through the watcher.** Several read-only
connections coexist, so a question about the library is answered whether or not
anything is serving — an agent asking what you have filed never depends on a
background process being up. The one case that excludes readers is a pass
holding the write lock, and that is exactly when the watcher can answer, so the
fallback costs a round trip instead of a thirty-second wait.

Nothing starts a watcher on your behalf. A read command that silently launched a
background process which spends money is the opposite of the point.

The socket lives in the runtime directory (`XDG_RUNTIME_DIR`, or `TMPDIR` on
macOS), one per library, mode `0600`. Not under the home directory with the rest
of the state: a socket path is capped near 104 bytes, and a library a few folders
deep would fail at `bind` with nothing but "path too long" to go on.

## The API key

```bash
sypy login       # prompts, stores it in the system keychain
sypy logout      # forget it
```

macOS Keychain and the Linux Secret Service, whichever the machine has. Both
unlock when you log in, so the watcher has the key after a reboot without
anything being typed — which a key exported in `.zshrc` does not, because
neither launchd nor systemd inherits the shell that installed the service.

**The stored key is the watcher's.** That is what `login` is for: a background
process cannot be handed a key any other way. It does not follow that every
command run by hand should quietly spend it, and the surprise there is
expensive — an `ingest` typed at a prompt looks free until the bill.

So **only `login`, `logout`, and the watcher ever read the keychain.** No other
command touches it, not even to write a better error message: reading it is what
makes a locked keyring put a password dialog in front of whoever is sitting
there. `whoami` and `doctor` ask the watcher instead, since it is the process
that would spend.

Be exact about the guarantee. A hand-typed `sypy ingest` still causes spending
when a watcher is running — the watcher does the filing, on its key, and prints
what it filed. What cannot happen is a command quietly reading the stored key and
spending it *itself*, unattributed. When routing like that, `--input` is
required: `ingest` otherwise files the current directory, which is a local
mistake when the key is in your shell and a spend on the service's key when it
is not.

`OPENAI_API_KEY` still works everywhere, and is unaffected by any of this. Setting
it for one command is a deliberate act with a key you chose for that run, which is
the opposite case. For the watcher the keychain wins over the environment, so
`login` is not shadowed by a profile still exporting last year's key.

`--key` takes the value directly, for a script. Without it the prompt is
hidden, so the key is not left in shell history.

A machine with no keychain — a container, a headless box with no Secret Service
— is not an error: it falls through to the environment, which is what a
container was going to use anyway. Nothing that worked before stops working.

`sypy whoami` says where the key is coming from, and prints its last
four characters rather than the key.

## Known gaps

- Only OpenAI is wired up, because that is the key the repo carries.
- No resumable run state beyond the database: an interrupted pass keeps the
  papers it filed and redoes the batch it was in the middle of — though it no
  longer pays for it, because the answers were banked before the file work.
- The bank closes the window between the model call and the rows. The narrower
  one inside it — a crash between reading a scan's pages and labelling them, in
  the same breath, with no file work in between — is not covered, because the
  page text is banked when the reading stage finishes rather than per document.
- Banked answers hold the model's reading of a document's first page, so
  clearing them (`sortyourpaperya cache --forget`) is the way to stop that text sitting in
  the library.
- `remove` deletes the stored file, which is the only copy when the document
  arrived by move. There is no unfile-but-keep option.
- Category steering sends at most 200 existing paths; a larger library sends its
  alphabetically first.
- Only watchers claim folders. A hand-run `sortyourpaperya ingest` racing a watcher can
  still file the same document twice.
- Steering can also mislead. A 1990 radiology paper joined an existing
  `Machine Learning/Explainable AI/Medical Imaging` branch because it was the
  nearest thing present, where an unsteered run put it under
  `Medicine/Radiology`. `sortyourpaperya retag` is the fix when it happens.
- Moving a link by hand still does not re-tag anything: links are relative, so
  moving one to a different depth breaks it, and a rebuild puts it back. Use
  `sortyourpaperya retag`. Files you add to a document's folder are safe either way.
- `sortyourpaperya remove` deletes the document's whole store folder, including notes and
  anything else kept in it. It confirms first.
- A file written into the tree rather than the document's folder is reported by
  `sortyourpaperya tree`, not moved or deleted. It is not durable where it sits. If it is
  sitting exactly where a document's link belongs, that document is linked under
  an id-decorated name beside it instead; the file is never replaced.
- The spend ceiling counts requests and tokens, not money. It bounds the damage
  from a restart loop; it does not know what the model costs.
- Four batches run at once and each reserves its request before sending, so the
  ceiling is enforced at the request that crosses it — the tokens that request
  turns out to cost are recorded after, and can carry the day slightly past the
  token ceiling.
- `sortyourpaperya backup` copies; it does not rotate, prune, or verify old backups.
- The lock pins versions, not hashes.
- A library made before documents had folders needs `sortyourpaperya migrate-store` once.
