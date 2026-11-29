import { useState } from 'react'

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
 * Intro on first visit (once per browser session): the logo pops in at the centre, then moves
 * left while "AI Annotator" is revealed beside it, then the overlay fades out. Click to skip.
 * Skipped when the user asks the system for reduced motion.
 */
export function Intro() {
  const [show, setShow] = useState(shouldShow)
  if (!show) return null
  return (
    <div role="presentation" onClick={() => setShow(false)}
         onAnimationEnd={(e) => { if (e.target === e.currentTarget) setShow(false) }}
         className="intro-out fixed inset-0 z-50 flex cursor-pointer flex-col items-center justify-center bg-neutral-950">
      <div className="flex items-center">
        <span className="intro-logo flex h-16 w-16 items-center justify-center rounded-2xl bg-yellow-400 text-3xl text-neutral-950 shadow-[0_0_40px_rgb(250_204_21/0.45)]">✦</span>
        {/* Grows from zero width, so the logo slides left as the name is revealed. */}
        <span className="intro-reveal overflow-hidden whitespace-nowrap">
          <span className="intro-text block pl-4 font-display text-5xl font-semibold tracking-tight text-white">
            AI <span className="text-yellow-400">Annotator</span>
          </span>
        </span>
      </div>
      <span className="intro-bar mt-4 h-1 rounded-full bg-yellow-400" />
      <p className="intro-sub mt-3 text-sm text-yellow-200/80">AI-assisted image labeling</p>
    </div>
  )
}
