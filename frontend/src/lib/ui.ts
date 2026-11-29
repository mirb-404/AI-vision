// Shared Tailwind class strings. Theme: yellow + black. Yellow page, black header and buttons, white cards with a black border and a hard black shadow.
export const btn =
  'inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium ' +
  'transition duration-150 ease-out active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-2 ' +
  'focus-visible:outline-neutral-950 disabled:cursor-not-allowed disabled:opacity-40 disabled:active:scale-100'
// Disabled: solid grey, not a faded black (which turns olive on the yellow page).
export const btnPrimary = `${btn} bg-neutral-950 text-yellow-300 hover:bg-neutral-800 disabled:bg-neutral-400 disabled:text-neutral-100 disabled:opacity-100`
export const btnSecondary =
  `${btn} border-2 border-neutral-950 bg-white text-neutral-950 hover:bg-yellow-100`
export const btnDanger = `${btn} bg-transparent text-red-600 hover:bg-red-500/10`
export const input =
  'rounded-lg border border-neutral-300 bg-white px-2.5 py-1.5 text-sm text-neutral-900 transition ' +
  'placeholder:text-neutral-400 focus:border-neutral-900 focus:outline-none focus:ring-2 focus:ring-yellow-400/60'
export const card = 'rounded-xl border-2 border-neutral-950 bg-white shadow-[4px_4px_0_0_#0a0a0a]'
// Coloured top stripe per section, so each block of the page has its own colour.
export const accent = {
  yellow: 'border-t-4 border-t-yellow-400',
  black: 'border-t-4 border-t-neutral-950',
  amber: 'border-t-4 border-t-amber-500',
  red: 'border-t-4 border-t-red-500',
}
export const accentCycle = Object.values(accent)

export const statusStyle: Record<string, string> = {
  new: 'bg-neutral-200 text-neutral-800',
  in_progress: 'bg-amber-500/20 text-amber-700',
  done: 'bg-emerald-500/20 text-emerald-700',
}

export const fmt = (v: number | null | undefined, digits = 1) =>
  v == null || Number.isNaN(v) ? '–' : v.toFixed(digits)
