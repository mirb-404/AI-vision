// Shared Tailwind class strings. Theme: coffee & latte. Latte page, frosted-glass cards, espresso
// pill buttons with cream text; the espresso header is translucent glass.
export const btn =
  'inline-flex items-center justify-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-medium tracking-wide ' +
  'transition duration-150 ease-out active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-2 ' +
  'focus-visible:outline-coffee-800 disabled:cursor-not-allowed disabled:opacity-40 disabled:active:scale-100'
// Disabled: solid warm grey, not a faded espresso.
export const btnPrimary =
  `${btn} bg-coffee-900 text-coffee-50 shadow-sm hover:bg-coffee-700 disabled:bg-neutral-300 disabled:text-neutral-500 disabled:opacity-100`
export const btnSecondary =
  `${btn} border border-coffee-800/25 bg-white/60 text-coffee-900 backdrop-blur hover:border-coffee-800/50 hover:bg-white/90`
export const btnDanger = `${btn} bg-transparent text-brand-red hover:bg-brand-red/10`
export const input =
  'rounded-xl border border-coffee-800/15 bg-white/70 px-3 py-1.5 text-sm text-neutral-900 transition ' +
  'placeholder:text-neutral-400 focus:border-coffee-700 focus:outline-none focus:ring-2 focus:ring-coffee-400/60'
// Frosted-glass panel (see .glass in index.css): translucent white, blur, hairline border, soft shadow.
export const card =
  'glass rounded-2xl border border-white/70 shadow-[0_10px_30px_-12px_rgb(43_27_20/0.25)] ring-1 ring-coffee-800/5'
// Thin coloured top line per section, so each block of the page keeps its own tone.
export const accent = {
  latte: 'border-t-2 border-t-coffee-400',
  espresso: 'border-t-2 border-t-coffee-900',
  mocha: 'border-t-2 border-t-coffee-700',
  red: 'border-t-2 border-t-brand-red',
}
export const accentCycle = Object.values(accent)

export const statusStyle: Record<string, string> = {
  new: 'bg-neutral-200/80 text-neutral-700',
  in_progress: 'bg-coffee-400/50 text-coffee-800',
  done: 'bg-emerald-600/15 text-emerald-800',
}

export const fmt = (v: number | null | undefined, digits = 1) =>
  v == null || Number.isNaN(v) ? '–' : v.toFixed(digits)
