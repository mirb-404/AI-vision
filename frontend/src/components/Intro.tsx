import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { BRAND } from '../lib/brand'

const SEEN_KEY = 'intro-seen'

function shouldShow(): boolean {
  try {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false
    if (sessionStorage.getItem(SEEN_KEY)) return false
    sessionStorage.setItem(SEEN_KEY, '1')
  } catch {
    // storage blocked (private window): still play it, once per page load
  }
  return true
}

/**
 * Splash screen when the app opens (once per browser session): the logo pops in at the centre,
 * then moves left while "FlowMark" is revealed beside it, then it fades into the homepage.
 * Click or Esc skips it; skipped when the system asks for reduced motion.
 */
export function Intro() {
  const [open, setOpen] = useState(shouldShow)
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
  const onClose = () => setOpen(false)

  if (!open) return null
  return createPortal(
    <div role="presentation" onClick={onClose}
         onAnimationEnd={(e) => { if (e.target === e.currentTarget) onClose() }}
         className="intro-out fixed inset-0 z-50 flex cursor-pointer flex-col items-center justify-center bg-coffee-900">
      <div className="flex items-center">
        <span className="intro-logo flex h-16 w-16 items-center justify-center rounded-full bg-coffee-400 text-3xl text-coffee-900 shadow-[0_0_40px_rgb(227_193_173/0.45)]">✦</span>
        {/* Grid column grows from 0 to the name's own width, so the logo slides left as the name
            is revealed, and the full name always fits (no fixed width to clip it). */}
        <span className="intro-reveal grid">
          <span className="min-w-0 overflow-hidden">
            <span className="intro-text block whitespace-nowrap py-2 pl-4 pr-1 font-display text-6xl font-light italic leading-tight tracking-tight text-coffee-300">
              {BRAND}
            </span>
          </span>
        </span>
      </div>
      <span className="intro-bar mt-4 h-1 rounded-full bg-coffee-400" />
    </div>,
    document.body,
  )
}
