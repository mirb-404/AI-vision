import type { Tool } from '../store/annotate'

/** Tool metadata, shared by the toolbar, the tool-change toast and the tutorial. */
/** Eraser: a tilted block with a band, drawn as SVG (the ⌫ character read as "backspace"). */
const EraserIcon = (
  <svg viewBox="0 0 24 24" width="1.15em" height="1.15em" fill="none" stroke="currentColor" strokeWidth="2"
       strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M7 21h13" />
    <path d="M5.6 15.6 14.4 6.8a2 2 0 0 1 2.8 0l3 3a2 2 0 0 1 0 2.8L12.4 20.4a2 2 0 0 1-1.4.6H7.8a2 2 0 0 1-1.4-.6l-.8-.8a2 2 0 0 1 0-2.8Z" />
    <path d="m9.5 11.7 5.8 5.8" />
  </svg>
)

export const TOOLS: { id: Tool; key: string; label: string; icon: React.ReactNode; tip: string }[] = [
  { id: 'select', key: 'V', label: 'Move / fix', icon: '↖', tip: 'Tap a mark to select it, then drag it, resize it or change its name.' },
  { id: 'box', key: 'B', label: 'Draw box', icon: '▭', tip: 'Drag a rectangle around an object the AI missed.' },
  { id: 'polygon', key: 'P', label: 'Polygon', icon: '⬠', tip: 'Tap points around the outline; tap the first point or press Enter to close.' },
  { id: 'smart', key: 'S', label: 'Magic select', icon: '✦', tip: 'Tap any object and the AI outlines it for you (SAM). Missed a part? Double-tap the mark, tap the missing part, ✓.' },
  { id: 'erase', key: 'E', label: 'Eraser', icon: EraserIcon, tip: 'Tap any wrong mark to delete it. One tap per mistake; Ctrl+Z brings it back.' },
  { id: 'pan', key: 'H', label: 'Pan', icon: '✋', tip: 'Drag to move around the image. Use + / − or the wheel to zoom.' },
]

/** Tools in the simple view, easiest first. Polygon drawing is an expert tool. */
const SIMPLE_TOOLS: Tool[] = ['smart', 'box', 'select', 'erase', 'pan']

export function Toolbar({ tool, onTool, smartEnabled, simple, onUndo, onRedo, canUndo, canRedo }: {
  tool: Tool
  onTool: (t: Tool) => void
  smartEnabled: boolean
  simple: boolean
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
}) {
  const base = 'flex h-10 w-10 shrink-0 items-center justify-center rounded-lg text-lg transition duration-200 ease-out disabled:opacity-30'
  return (
    <nav className="flex shrink-0 items-center gap-1 overflow-x-auto border-b-2 border-neutral-950 bg-white md:border-r-2 px-2 py-1 md:w-14 md:flex-col md:border-b-0 md:border-r md:px-0 md:py-2">
      {(simple ? SIMPLE_TOOLS.map((id) => TOOLS.find((t) => t.id === id)!) : TOOLS).map((t) => {
        const disabled = t.id === 'smart' && !smartEnabled
        const active = tool === t.id
        return (
          <button
            key={t.id}
            data-tour={`tool-${t.id}`}
            title={disabled ? `${t.label}: AI is off or not available` : `${t.label} (${t.key})`}
            aria-label={t.label}
            aria-pressed={active}
            disabled={disabled}
            onClick={() => onTool(t.id)}
            className={`${base} ${active
              ? 'animate-tool-pop bg-neutral-950 text-yellow-400 shadow-md shadow-black/20'
              : 'text-neutral-600 hover:bg-neutral-200 hover:text-neutral-900'} ${
              t.id === 'smart' && !disabled && !active ? '!text-amber-600' : ''}`}
          >
            {t.icon}
          </button>
        )
      })}
      <div className="mx-1 h-8 w-px shrink-0 bg-neutral-200 md:mx-0 md:my-2 md:h-px md:w-8" />
      <div data-tour="history" className="flex gap-1 md:flex-col">
        <button title="Undo (Ctrl+Z)" aria-label="Undo" onClick={onUndo} disabled={!canUndo}
                className={`${base} text-neutral-600 hover:bg-neutral-200 hover:text-neutral-900`}>↶</button>
        <button title="Redo (Ctrl+Y)" aria-label="Redo" onClick={onRedo} disabled={!canRedo}
                className={`${base} text-neutral-600 hover:bg-neutral-200 hover:text-neutral-900`}>↷</button>
      </div>
    </nav>
  )
}
