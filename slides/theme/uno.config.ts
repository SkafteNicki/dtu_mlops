// The five colour tokens decks may use (text-accent, border-line, bg-surface, ...). See the "Colour" section in
// slides/README.md; scripts/check_decks.py rejects raw palette colours.
export default {
  theme: {
    colors: {
      accent: 'var(--accent)',
      ink: 'var(--ink)',
      muted: 'var(--muted)',
      surface: 'var(--surface)',
      line: 'var(--line)',
    },
  },
}
