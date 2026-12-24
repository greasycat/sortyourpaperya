# Vendored browser libraries

Shipped rather than loaded from a CDN, so the reader works offline and what you
are reading is not announced to anyone. From npm, unmodified except that
`sourceMappingURL` comments naming files not shipped here are removed.

| Folder | Package | Version | Licence |
|---|---|---|---|
| `pdfjs` | pdfjs-dist | 6.5.438 | Apache-2.0 |

`pdfjs` leaves out the QuickJS sandbox, which runs scripts inside PDFs; the
reader does not. To update one, copy the same files from the new package.
