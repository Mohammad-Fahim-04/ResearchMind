import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function ResearchReport({ report }) {
    const markdownFence = /^\s*```(?:markdown|md)?[ \t]*\r?\n/i
    const unwrappedReport = markdownFence.test(report)
        ? report
            .replace(markdownFence, '')
            .replace(/\r?\n```[ \t]*\s*$/, '')
        : report
    const displayReport = unwrappedReport
        .replace(/^## Sources[ \t]*(?:\r?\n|$)[\s\S]*/m, '')
        .trimEnd()

    function downloadReport() {
        const blob = new Blob([report], { type: 'text/markdown' })
        const url = URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        const safeTopic = report.split('\n')[0].replace(/^#\s*/, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'research-report'
        link.download = `${safeTopic}.md`
        link.click()
        URL.revokeObjectURL(url)
    }

    function renderLink({ node, href, ...props }) {
        function handleClick(event) {
            if (!href) return

            let url
            try {
                url = new URL(href, window.location.href)
            } catch {
                return
            }

            if (
                (url.protocol === 'http:' || url.protocol === 'https:') &&
                url.origin !== window.location.origin
            ) {
                event.preventDefault()
                window.open(href, '_blank', 'noopener,noreferrer')
            }
        }

        return (
            <a
                {...props}
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                onClick={handleClick}
            />
        )
    }

    return <article className="report-card"><div className="report-heading"><div><div className="section-kicker">The finished thought <span>03</span></div><h2>Final research report</h2></div><button type="button" className="download-button" onClick={downloadReport}>↓ Download report</button></div><div className="markdown-content"><ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: renderLink }}>{displayReport}</ReactMarkdown></div></article>
}