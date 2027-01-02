// Text a layout shows from the frontmatter, so prezzi's editor can change it (`data-frontmatter="<field>"`).
// The same contract as `@prezzi/core/layout`, which plain Slidev does not have.
const INLINE = /&lt;(\/?(?:strong|em|u|s))&gt;|&lt;span style="((?:font-size|color): [\w.#%(),\s-]+(?:; color: [\w.#%(),\s-]+)?)"&gt;|&lt;(\/span)&gt;/g

/** The field as HTML: escaped text, line breaks and the inline formatting tags the editor writes. */
export const fieldHtml = (value: unknown) =>
  String(value ?? '')
    .replace(/&(?!(?:amp|lt|gt);)/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(INLINE, (_, tag, style, span) => (style ? `<span style="${style}">` : `<${tag ?? span}>`))
    .replace(/\n/g, '<br data-visual-line-break>')

/** Where the editor moved, scaled, rotated or resized the element. */
export function fieldStyle(frontmatter: Record<string, any>, field: string) {
  const { x, y } = frontmatter.visualPos?.[field] ?? {}
  const scale = frontmatter.visualScale?.[field]
  const rotate = frontmatter.visualRotate?.[field]
  const width = frontmatter.visualWidth?.[field]
  return {
    translate: x === undefined ? undefined : `${x}px ${y}px`,
    scale: scale === undefined ? undefined : typeof scale === 'number' ? String(scale) : `${scale.x} ${scale.y}`,
    rotate: rotate ? `${rotate}deg` : undefined,
    width: width ? `${width.value ?? width}px` : undefined,
  }
}
