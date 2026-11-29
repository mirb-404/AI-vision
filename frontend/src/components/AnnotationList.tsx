import { useState } from 'react'
import type { Annotation, Label, Source } from '../api/types'
import { useAnnotate } from '../store/annotate'

/** Icon button in a mark's action row: 32 x 28 px, bordered, so it is easy to see and to hit. */
const ACTION = 'touch-target flex h-7 w-8 items-center justify-center rounded-md border border-neutral-400 bg-white text-base leading-none hover:border-neutral-900 hover:bg-ink-100'

const SOURCE_BADGE: Record<Source, { text: string; cls: string }> = {
  manual: { text: 'you', cls: 'bg-neutral-300 text-neutral-800' },
  ai: { text: '✦ AI', cls: 'bg-neutral-950 text-ink-300' },
  ai_edited: { text: '✦ AI · fixed', cls: 'bg-amber-500/20 text-amber-700' },
}

export function AnnotationList({ labels, samEnabled, alikeEnabled, simple, onFindSimilar, onRemember, onRename, onFindMoreHere }: {
  labels: Label[]
  samEnabled: boolean
  alikeEnabled: boolean
  simple: boolean
  onFindSimilar: (a: Annotation) => void
  /** ★: remember this object as a pattern, suggested in every project. */
  onRemember: (a: Annotation) => void
  /** ✎: give this mark any name; a name that is not a label yet becomes one (the user typed it). */
  onRename: (a: Annotation, name: string) => void
  /** ⊕: rescan only this image for more of this exact object. */
  onFindMoreHere: (a: Annotation) => void
}) {
  const { annotations, selectedId, select, update, remove, startRefine } = useAnnotate()
  const [renaming, setRenaming] = useState<{ id: string; text: string } | null>(null)
  const save = (a: Annotation, text: string) => {
    setRenaming(null)
    if (text.trim()) onRename(a, text.trim())
  }
  const colorOf = (id: number) => labels.find((l) => l.id === id)?.color ?? '#94a3b8'

  return (
    <section className="space-y-1.5">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-neutral-600">
        {simple ? 'Objects on this image' : 'Annotations'} ({annotations.length})
      </h3>
      {annotations.length === 0 && (
        <p className="text-xs text-neutral-500">
          {simple ? 'Nothing marked yet. Tap an object with ✦ Magic select, or wait for the AI.' : 'Nothing labeled on this image yet.'}
        </p>
      )}
      <datalist id="mark-label-names">
        {labels.map((l) => <option key={l.id} value={l.name} />)}
      </datalist>
      <ul className="space-y-1">
        {annotations.map((a) => {
          const badge = SOURCE_BADGE[a.source]
          if (renaming?.id === a.id) {
            return (
              <li key={a.id} className="flex items-center gap-1 rounded bg-ink-400/15 px-1.5 py-1 text-xs">
                <input autoFocus list="mark-label-names" value={renaming.text} aria-label="New name"
                       placeholder={`New name (now ${labels.find((l) => l.id === a.label_id)?.name ?? 'unnamed'})`}
                       onChange={(e) => setRenaming({ id: a.id, text: e.target.value })}
                       onKeyDown={(e) => {
                         e.stopPropagation() // typing must not trigger editor shortcuts
                         if (e.key === 'Enter') save(a, renaming.text)
                         if (e.key === 'Escape') setRenaming(null)
                       }}
                       className="min-w-0 flex-1 rounded border border-neutral-400 bg-white px-1.5 py-0.5 text-neutral-900 outline-none focus:border-neutral-900" />
                <button className="rounded px-1 text-emerald-600 hover:bg-emerald-400/10 disabled:opacity-40"
                        disabled={!renaming.text.trim()} onClick={() => save(a, renaming.text)}>✓ Save</button>
                <button className="rounded px-1 text-neutral-600 hover:bg-neutral-200" onClick={() => setRenaming(null)}>Cancel</button>
              </li>
            )
          }
          return (
            <li key={a.id} onClick={() => { select(a.id); useAnnotate.getState().setTool('select') }}
                className={`flex cursor-pointer flex-wrap items-center gap-1.5 rounded px-1.5 py-1 text-xs ${
                  a.id === selectedId ? 'bg-neutral-200 ring-1 ring-neutral-400' : 'hover:bg-neutral-100'}`}>
              <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: colorOf(a.label_id) }} />
              {/* Long names: the select keeps a usable width and the buttons wrap to the next line. */}
              <select value={a.label_id} onClick={(e) => e.stopPropagation()} title={labels.find((l) => l.id === a.label_id)?.name}
                      onChange={(e) => update(a.id, { label_id: Number(e.target.value) })}
                      className="min-w-[8rem] max-w-full flex-1 truncate rounded border border-neutral-400 bg-neutral-100 px-1 py-0.5">
                {labels.map((l) => <option key={l.id} value={l.id}>{l.name}</option>)}
              </select>
              {!simple && <span className="text-neutral-500">{a.kind === 'box' ? '▭' : '⬠'}</span>}
              <span className={`rounded px-1 py-0.5 ${badge.cls}`}>{badge.text}</span>
              {/* Action buttons on their own row, big enough to see and hit. */}
              <div className="flex w-full flex-wrap gap-1 pl-4">
                {a.kind === 'box' && samEnabled && (
                  <button title="Outline this object exactly with AI" aria-label="Outline exactly" className={`${ACTION} text-neutral-900`}
                          onClick={(e) => { e.stopPropagation(); startRefine(a.id, a.geometry) }}>✦</button>
                )}
                {alikeEnabled && (
                  <button title="Find more of this here: rescan only this image" aria-label="Find more here"
                          className={`${ACTION} text-neutral-900`}
                          onClick={(e) => { e.stopPropagation(); onFindMoreHere(a) }}>⊕</button>
                )}
                {alikeEnabled && (
                  <button title="Find every object of this kind in all images" aria-label="Find alike objects"
                          className={`${ACTION} text-neutral-900`}
                          onClick={(e) => { e.stopPropagation(); onFindSimilar(a) }}>⧉</button>
                )}
                {alikeEnabled && (
                  <button title="Remember this object: the AI suggests it in every project from now on"
                          aria-label="Remember as pattern" className={`${ACTION} text-amber-600`}
                          onClick={(e) => { e.stopPropagation(); onRemember(a) }}>★</button>
                )}
                <button title="Rename: type any name (a new name becomes a label)" aria-label="Rename"
                        className={`${ACTION} text-neutral-800`}
                        onClick={(e) => { e.stopPropagation(); select(a.id); setRenaming({ id: a.id, text: '' }) }}>✎</button>
                <button title="Delete" aria-label="Delete" className={`${ACTION} text-neutral-600 hover:!border-red-500 hover:!text-red-600`}
                        onClick={(e) => { e.stopPropagation(); remove(a.id) }}>✕</button>
              </div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
