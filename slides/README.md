# Lecture slides

One [Slidev](https://sli.dev) deck per lecture, all in one pnpm project with a shared theme. Decks are published at
`https://skaftenicki.github.io/dtu_mlops/slides/<deck>/`, each with a PDF download button.

```text
slides/
  <deck>/slides.md      the deck; name = topic in snake_case = permanent URL, no day numbers
  <deck>/public/        images used in slides.md, referenced as /<file>
  <deck>/images/        images used by this deck's components, imported from there
  <deck>/components/    Vue components only this deck uses
  theme/                look, layouts and components shared by all decks
  scripts/              build, source checks and render checks
```

## Commands

Run from the repository root (needs Node 22.22+ and pnpm 10):

```bash
just slides-install             # once
just slides-dev cloud           # live preview at http://localhost:3030, presenter view at /presenter
just slides-build cloud         # build one deck into slides/dist/, or all decks without a name
just slides-check cloud         # render the built deck and report overflow, collisions and tiny text
just slides-lint                # formatting and source checks
```

`slides-check` also writes every slide and contact sheets to `slides/<deck>/.render/`. Look at them: a clean check does
not mean a good slide.

## Editing in the browser

The decks are written so that [prezzi](https://github.com/syv-ai/prezzi), Slidev with a visual editor, can edit them.
Run `prezzi dev slides/cloud`, double-click a text, type, and the change is saved to `slides.md`. Text that comes from a
component needs one more click. The website is still built with plain Slidev, so prezzi is optional.

The editor can only change text it finds again in `slides.md`, so:

* **Write slide text as HTML, not Markdown.** Keep a slide free of blank lines, except around code fences.
  `just slides-lint` reports Markdown text.
* **Give each text its own element** with only bare `<strong>`, `<em>`, `<u>` or `<s>` inside. A link, `<code>`, an icon
  or a class on an inline tag locks the whole element, so put icons next to the text element and not in it.
* **Put `v-click` and `:class` on a wrapper** with another tag: `<div v-click><p>Text</p></div>`, not `<p v-click>`.
* **Pass component text as a prop** and mark the element that shows it with `data-visual-prop="label"`, or
  `data-visual-prop="lines.0"` for a list. prezzi refuses to start if the mark is missing.
* **Do not set `routerMode: hash`** in a deck or the theme: the editor reads the slide number from the URL path. The
  website build sets it itself.

Labels in drawings, numbers in charts, code and the Sources slide can only be edited in the files.

## Writing a deck

A lecture is 30-45 minutes and motivates the day; the exercises teach the details. Aim for about 35 minutes. A slide has
one point and preferably a figure, real data or a question for the room. Text-only slides are the exception.

* **Start from this headmatter:**

    ```yaml
    ---
    theme: ../theme
    title: The cloud
    subtitle: Yesterday GitHub lent you a computer. Today you rent one.
    info: Lecture in 02476 Machine Learning Operations, DTU
    exportFilename: cloud
    duration: 45min
    layout: cover
    defaults:
      layout: default
    ---
    ```

* **Layouts:** `cover` (title and subtitle from the headmatter, and a `::figure::` slot) and `default`. For other
  looks, set `class: center`, `class: section` or `class: quote` in the frontmatter of a slide.
* **Components:** `<LifecycleLoop>`, `<TechDebt>`, `<Quiz>`, `<Discuss>`, `<Robot>` and `<Say>`; usage is documented at
  the top of each file in `theme/components/`. `<Robot>` is the character of the course, for covers and comic strips.
  Icons come from Iconify: `<logos-docker-icon />`, `<simple-icons-wandb />`, `<mdi-cloud />`.
* **Classes:** `.kicker`, `.lede`, `.callout` (at most one per slide), `.col`, `.tag`, `.steps`, `.big`, `.small`.
* **No closing meme slide.** Memes that make a teaching point are fine anywhere else.
* **Names:** use the module's name for a tool. If the product was renamed, use the current name and add
  "(formerly ...)".

### Colour

Red means "look here", and it is the only accent. Everything else is neutral. Both colour schemes come from five tokens,
usable as `text-accent`, `bg-surface`, `border-line` and so on, or as `var(--accent)` in SVG and CSS:

| Token | Used for |
| --- | --- |
| `accent` | the one thing on the slide that matters |
| `ink` | text |
| `muted` | secondary text |
| `surface` | code blocks, callouts and boxes |
| `line` | rules and borders (`--outline` for diagram boxes that must be visible from the back row) |

Emphasise words with **bold**, not colour. In Mermaid, mark the important node with `class X hl` and set no other
colours. A raw colour is only allowed when it is the content, such as a brand colour or a series in a real plot. Mark
that line with an `encoding:` comment. Decks are designed in dark mode and must also be readable in light mode.

### Sources

Cite claims and figures as `[1]` and list them for that slide in `<div class="footline">[1] ...</div>`. The last slide,
titled "Sources", lists all of them with links in `<div class="sources">`. Numbers start over in every deck.

### Comments

* A **speaker note** is the last comment on a slide and shows up in the presenter view. Notes are optional, have at most
  three one-line bullets, and hold the point to land, text cut from the slide or context for a source.
* A **maintenance comment** starts with `src:`, `fig:` or `todo:` and is never last on a slide.
