import { useAnnotate } from '../store/annotate'

/**
 * Every change on this image, newest first. Nothing is lost by an undo by mistake: tap any step
 * to go back to it (the jump is a new step, so it can be undone too). Undo / redo buttons and
 * Ctrl+Z / Ctrl+Y work as before.
 */
export function HistoryPanel() {
  const { timeline, annotations, past, future, undo, redo, restore } = useAnnotate()
  const steps = [...timeline].reverse()
  const time = (at: number) => new Date(at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  const btn = 'touch-target flex h-7 items-center gap-1 rounded-md border border-neutral-400 bg-white px-2 text-xs hover:border-neutral-900 hover:bg-ink-100 disabled:opacity-40'

  return (
    <details className="group text-xs" data-tour="history-panel">
      <summary className="flex cursor-pointer list-none items-center justify-between font-semibold uppercase tracking-wide text-neutral-600">
        <span>⟲ History ({Math.max(timeline.length - 1, 0)})</span>
        <span className="text-neutral-500 group-open:rotate-90">›</span>
      </summary>
      <div className="mt-2 flex gap-1.5">
        <button className={btn} onClick={undo} disabled={!past.length} title="Undo (Ctrl+Z)">↶ Undo</button>
        <button className={btn} onClick={redo} disabled={!future.length} title="Redo (Ctrl+Y)">↷ Redo</button>
      </div>
      <ol className="mt-2 max-h-56 space-y-1 overflow-y-auto">
        {steps.map((s) => {
          const current = s.annotations === annotations
          return (
            <li key={s.id}>
              <button onClick={() => restore(s.id)} disabled={current}
                      title={current ? 'You are here' : 'Go back to this step (can be undone)'}
                      className={`flex w-full items-center gap-2 rounded-md border px-2 py-1 text-left ${
                        current ? 'border-neutral-900 bg-ink-100 font-semibold' : 'border-neutral-300 hover:border-neutral-900 hover:bg-ink-50'}`}>
                <span className="shrink-0 font-mono text-[0.7rem] text-neutral-500">{time(s.at)}</span>
                <span className="min-w-0 flex-1 break-words">{s.what}</span>
                <span className="shrink-0 text-neutral-500">{s.annotations.length}</span>
              </button>
            </li>
          )
        })}
      </ol>
    </details>
  )
}
