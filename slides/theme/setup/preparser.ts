// Slidev names a slide after its markdown heading. Our headings are HTML, so that prezzi can edit them: take the name
// from the <h1>. The overview, the go-to dialog and the PDF outline use it.
export default () => [
  {
    name: 'title-from-h1',
    transformSlide(content: string, frontmatter: Record<string, any>) {
      const heading = content.match(/<h1[^>]*>([\s\S]*?)<\/h1>/)?.[1]
      if (heading && !frontmatter.title)
        frontmatter.title = heading.replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')
      return undefined
    },
  },
]
