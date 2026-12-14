// Markdown for agent answers, guides, and .md previews. Code fences get the
// same highlighted CodeBlock as tool calls.
import { createContext, memo, useContext } from 'react'
import ReactMarkdown, { defaultUrlTransform } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { cx } from '../lib/cx'
import { CodeBlock } from './CodeBlock'

/**
 * Images load by themselves only from this server (or inline data). Agent text
 * could otherwise make the browser send data to any address just by showing it.
 */
function isLocalImage(src) {
  try {
    const url = new URL(src, window.location.href)
    return url.protocol === 'data:' || url.protocol === 'blob:' || url.origin === window.location.origin
  } catch {
    return false
  }
}

/**
 * Where links to files go. A provider passes {claims(href), open(href), describe(href)}:
 * links it claims open inside the app (a model in the viewer, a FASTA file in the
 * Sequence tab, ...) instead of in a new browser tab.
 */
export const MarkdownLinkContext = createContext(null)

// file:// links stay so the app can open them; everything else as react-markdown cleans it.
const urlTransform = (url) => (/^file:\/\//i.test(url) ? url : defaultUrlTransform(url))

function Link({ href, children, node, ...props }) {
  const links = useContext(MarkdownLinkContext)
  if (links && href && links.claims(href)) {
    return (
      <a
        href={href}
        title={links.describe(href)}
        onClick={(event) => {
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return
          event.preventDefault()
          links.open(href)
        }}
        {...props}
      >
        {children}
      </a>
    )
  }
  return (
    <a href={href} target="_blank" rel="noreferrer noopener" {...props}>
      {children}
    </a>
  )
}

const components = {
  a: Link,
  img: ({ src, alt, node, ...props }) => {
    if (src && isLocalImage(src)) return <img src={src} alt={alt || ''} {...props} />
    if (!src) return alt ? <span>{alt}</span> : null
    return (
      <a href={src} target="_blank" rel="noreferrer noopener">
        {alt || src}
      </a>
    )
  },
  pre: ({ children }) => <>{children}</>,
  code: ({ className, children, node, ...props }) => {
    const match = /language-([\w-]+)/.exec(className || '')
    const text = String(children ?? '')
    const isBlock = Boolean(match) || text.includes('\n')
    if (!isBlock) {
      return (
        <code className={className} {...props}>
          {children}
        </code>
      )
    }
    return <CodeBlock code={text.replace(/\n$/, '')} language={match?.[1]} className="my-3" />
  },
}

export const Markdown = memo(function Markdown({ children, className, size = 'md' }) {
  return (
    <div className={cx('prose', size === 'sm' && 'prose-sm', className)}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components} urlTransform={urlTransform}>
        {children || ''}
      </ReactMarkdown>
    </div>
  )
})
