// Shared Tailwind class strings. Theme: gray & black. Light grey page, frosted-glass cards, black
// pill buttons with white text; the black header is translucent glass.
export const btn =
  'touch-target inline-flex items-center justify-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-medium tracking-wide ' +
  'transition duration-150 ease-out active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-2 ' +
  'focus-visible:outline-ink-800 disabled:cursor-not-allowed disabled:opacity-40 disabled:active:scale-100'
// Disabled: solid light grey, not a faded black.
export const btnPrimary =
  `${btn} bg-ink-900 text-ink-50 shadow-sm hover:bg-ink-700 disabled:bg-neutral-300 disabled:text-neutral-500 disabled:opacity-100`
export const btnSecondary =
  `${btn} border border-ink-400 bg-white/70 text-ink-900 backdrop-blur hover:border-ink-900 hover:bg-white`
export const btnDanger = `${btn} bg-transparent text-brand-red hover:bg-brand-red/10`
export const input =
  'rounded-xl border border-ink-400 bg-white/80 px-3 py-1.5 text-sm text-neutral-900 transition ' +
  'placeholder:text-neutral-400 focus:border-ink-700 focus:outline-none focus:ring-2 focus:ring-ink-400/60'
// Frosted-glass panel (see .glass in index.css): translucent white, blur, hairline border, soft shadow.
export const card =
  'glass rounded-2xl border border-ink-300 shadow-[0_10px_30px_-12px_rgb(9_9_11/0.25)]'
// Thin coloured top line per section, so each block of the page keeps its own tone.
export const accent = {
  light: 'border-t-2 border-t-ink-400',
  dark: 'border-t-2 border-t-ink-900',
  mid: 'border-t-2 border-t-ink-600',
  red: 'border-t-2 border-t-brand-red',
}
export const accentCycle = Object.values(accent)

export const statusStyle: Record<string, string> = {
  new: 'bg-neutral-200/80 text-neutral-700',
  in_progress: 'bg-ink-400/50 text-ink-800',
  done: 'bg-emerald-600/15 text-emerald-800',
}

export const fmt = (v: number | null | undefined, digits = 1) =>
  v == null || Number.isNaN(v) ? '–' : v.toFixed(digits)
