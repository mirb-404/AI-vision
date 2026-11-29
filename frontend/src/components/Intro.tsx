import { useEffect } from 'react'
import { createPortal } from 'react-dom'

/**
 * Product intro, started from the homepage button: the logo pops in at the centre, then moves
 * left while "AI Annotator" is revealed beside it, then the overlay fades out by itself.
 * Click or Esc skips it.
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
    <div role="presentation" onClick={onClose}
         onAnimationEnd={(e) => { if (e.target === e.currentTarget) onClose() }}
         className="intro-out fixed inset-0 z-50 flex cursor-pointer flex-col items-center justify-center bg-neutral-950">
      <div className="flex items-center">
        <span className="intro-logo flex h-16 w-16 items-center justify-center rounded-2xl bg-yellow-400 text-3xl text-neutral-950 shadow-[0_0_40px_rgb(250_204_21/0.45)]">✦</span>
        {/* Grid column grows from 0 to the name's own width, so the logo slides left as the name
            is revealed, and the full name always fits (no fixed width to clip it). */}
        <span className="intro-reveal grid">
          <span className="min-w-0 overflow-hidden">
            <span className="intro-text block whitespace-nowrap py-2 pl-4 pr-1 font-display text-5xl font-semibold leading-tight tracking-tight text-white">
              AI <span className="text-yellow-400">Annotator</span>
            </span>
          </span>
        </span>
      </div>
      <span className="intro-bar mt-4 h-1 rounded-full bg-yellow-400" />
    </div>,
    document.body,
  )
}
