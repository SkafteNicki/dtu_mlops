// Diagrams are neutrals plus one accent. Decks never set diagram colours: they write `class X hl` for the one node
// that matters, and `themeCSS` below paints it.
// (Slidev renders diagrams in a shadow root, so the theme stylesheet can't reach them.)
export default (() => {
  const dark = typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
  const t = dark
    ? { bg: '#161415', ink: '#e5e0df', muted: '#a8a2a0', surface: '#262223', line: '#766e70', accent: '#e83f48' }
    : { bg: '#ffffff', ink: '#1a1718', muted: '#5c5657', surface: '#f3f1f0', line: '#a8a09c', accent: '#990000' }
  return {
    theme: 'base',
    themeCSS: `
      .hl > :is(rect, polygon, circle, path) { fill: ${t.accent} !important; stroke: ${t.accent} !important; }
      .hl :is(span, p, text, .nodeLabel) { color: #fff !important; fill: #fff !important; }
    `,
    flowchart: { curve: 'basis', padding: 14 },
    themeVariables: {
      darkMode: dark,
      background: t.bg,
      fontFamily: 'Barlow, sans-serif',
      fontSize: '18px',
      primaryColor: t.surface,
      primaryBorderColor: t.line,
      primaryTextColor: t.ink,
      secondaryColor: t.surface,
      tertiaryColor: t.bg,
      tertiaryBorderColor: t.line,
      lineColor: t.muted,
      textColor: t.ink,
      edgeLabelBackground: t.bg,
      clusterBkg: 'transparent',
      clusterBorder: t.line,
    },
  }
})
