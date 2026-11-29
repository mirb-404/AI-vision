import { useEffect } from 'react'
import { createPortal } from 'react-dom'

const FEATURES: { icon: string; title: string; body: string }[] = [
  { icon: '✦', title: 'AI marks first', body: 'Open an image: the AI marks what it knows and asks about the rest.' },
  { icon: '✎', title: 'Yes · Rename · No', body: 'Right box, wrong name? Rename it. Wrong mark? Erase it in one tap.' },
  { icon: '⧉', title: 'Find alike', body: 'Mark one object, the AI finds the others in every image.' },
  { icon: '★', title: 'Saved patterns', body: 'Teach an object once, it is suggested in every project. No training.' },
  { icon: '⬠', title: 'Exact outlines', body: 'Tap an object for its outline. One pixel, one object.' },
  { icon: '⇩', title: 'Any image, any label', body: 'Your own labels, any domain. Export COCO, YOLO or VOC.' },
]

/**
 * Product intro, started from the homepage button: the logo pops in and slides left while
 * "AI Annotator" is revealed, then the main features appear as cards. Esc, a click outside the
 * cards or "Let's go" closes it.
 */
export function Intro({ open, onClose }: { open: boolean; onClose: () => void }) {
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null
  // Portal: the page's fade-in transform would otherwise make `fixed` relative to <main>.
  return createPortal(
    <div role="dialog" aria-modal="true" aria-label="Product intro" onClick={onClose}
         className="fixed inset-0 z-50 flex animate-fade-in flex-col items-center justify-center overflow-y-auto bg-neutral-950 px-4 py-8">
      <div className="flex items-center">
        <span className="intro-logo flex h-14 w-14 items-center justify-center rounded-2xl bg-yellow-400 text-2xl text-neutral-950 shadow-[0_0_40px_rgb(250_204_21/0.45)]">✦</span>
        {/* Grid column grows from 0 to the name's own width, so the logo slides left as the name
            is revealed, and the full name always fits (no fixed width to clip it). */}
        <span className="intro-reveal grid">
          <span className="min-w-0 overflow-hidden">
            <span className="intro-text block whitespace-nowrap py-2 pl-4 pr-1 font-display text-4xl font-semibold leading-tight tracking-tight text-white sm:text-5xl">
              AI <span className="text-yellow-400">Annotator</span>
            </span>
          </span>
        </span>
      </div>
      <span className="intro-bar mt-3 h-1 rounded-full bg-yellow-400" />
      <p className="intro-sub mt-3 text-sm text-yellow-200/80">AI does the bulk. You fix the rest.</p>

      <ul className="mt-8 grid w-full max-w-3xl gap-3 sm:grid-cols-2 lg:grid-cols-3" onClick={(e) => e.stopPropagation()}>
        {FEATURES.map((f, i) => (
          <li key={f.title} className="intro-card rounded-xl border-2 border-yellow-400/80 bg-neutral-900 p-3"
              style={{ animationDelay: `${1000 + i * 110}ms` }}>
            <div className="flex items-center gap-2 font-semibold text-white">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-yellow-400 text-neutral-950">{f.icon}</span>
              {f.title}
            </div>
            <p className="mt-1.5 text-sm leading-snug text-neutral-300">{f.body}</p>
          </li>
        ))}
      </ul>
      <button onClick={onClose} className="intro-card mt-6 rounded-lg bg-yellow-400 px-5 py-2 font-semibold text-neutral-950 hover:bg-yellow-300"
              style={{ animationDelay: `${1000 + FEATURES.length * 110}ms` }}>
        Let's go
      </button>
    </div>,
    document.body,
  )
}
