import { useState } from 'react'
import { btnSecondary } from '../lib/ui'
import type { Feedback } from '../api/types'
import { useAnnotate, type Proposal } from '../store/annotate'

/**
 * The AI assistant panel (YOLO pre-labels). Simple view: two plain switches and "Is this a …?"
 * questions. Expert view adds the confidence slider and score percentages.
 * Each question has Yes / Rename / No: when the box is right but the name is wrong, Rename keeps
 * the box under the name the user types (an existing label, or a new one the user creates).
 */
export function ProposalPanel({ available, detail, detecting, simple, autoSuggest, onAutoSuggest, autoAccept,
                                onAutoAccept, outlines, outlinesAvailable, onOutlines, onDetect, onAccept, onReject, labelNames, learned, onResetLearned }: {
  available: boolean
  detail?: string
  detecting: boolean
  simple: boolean
  autoSuggest: boolean
  onAutoSuggest: (on: boolean) => void
  autoAccept: boolean
  onAutoAccept: (on: boolean) => void
  /** AI labels traced as exact outlines (SAM) instead of boxes. */
  outlines: boolean
  outlinesAvailable: boolean
  onOutlines: (on: boolean) => void
  onDetect: () => void
  onAccept: (items: Proposal[]) => void
  onReject: (items: Proposal[]) => void
  /** Project label names, offered while renaming a suggestion. */
  labelNames: string[]
  /** Rules learned from this project's answers (null = none yet). */
  learned: Feedback | null
  onResetLearned: () => void
}) {
  const { proposals, confThreshold, setConfThreshold, selectedProposalId, selectProposal } = useAnnotate()
  const visible = proposals.filter((p) => p.score >= confThreshold).sort((a, b) => b.score - a.score)
  const [renaming, setRenaming] = useState<{ id: string; text: string } | null>(null)
  const acceptAs = (p: Proposal, name: string) => {
    const n = name.trim()
    setRenaming(null)
    if (!n) return
    onAccept([n.toLowerCase() === p.label.toLowerCase() ? p : { ...p, label: n, renamedFrom: p.label }])
  }

  return (
    <section className="space-y-2">
      <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-neutral-600">
        <span className={detecting ? 'ai-sparkle ai-text' : 'ai-text'}>✦</span>
        {simple ? 'AI assistant' : 'AI assistant (YOLO)'}
      </h3>

      <Switch on={autoSuggest} disabled={!available} onChange={onAutoSuggest}
              title="Always on" hint="AI looks at every image you open" />
      <Switch on={autoAccept} disabled={!available} onChange={onAutoAccept}
              title="Mark sure objects for me" hint="Only unsure ones are asked about" />
      <Switch on={outlines && outlinesAvailable} disabled={!available || !outlinesAvailable} onChange={onOutlines}
              title="Exact outlines" hint="AI traces each object's edge, not just a box" />

      <button className={`relative w-full overflow-hidden rounded-md p-px text-sm disabled:opacity-50 ${detecting ? '' : 'bg-neutral-300'}`}
              onClick={onDetect} disabled={!available || detecting}
              title={available ? undefined : detail}>
        {detecting && <span className="ai-gradient absolute inset-0" />}
        <span className="relative flex items-center justify-center gap-1.5 rounded-[5px] bg-neutral-100 px-3 py-1.5 font-medium text-neutral-900 hover:bg-neutral-200">
          {detecting ? <><span className="ai-sparkle ai-text">✦</span><span className="ai-text">Finding objects…</span></>
                     : <>✦ {autoSuggest ? 'Look again' : 'Find objects in this image'}</>}
        </span>
      </button>
      {learned && (() => {
        const rules = Object.entries(learned.labels)
        const bars = rules.filter(([, r]) => r.min_score != null).length
        const trusted = rules.filter(([, r]) => r.trusted).map(([n]) => n)
        const fixes = Object.entries(learned.renames)
        if (!bars && !trusted.length && !fixes.length) return null
        return (
          <div className="rounded-md border border-neutral-300 bg-yellow-50 px-2 py-1.5 text-[11px] text-neutral-700">
            <div className="flex items-center justify-between gap-2 font-semibold text-neutral-900">
              ✦ Learned from your answers
              <button className="font-normal text-neutral-600 underline underline-offset-2 hover:text-neutral-950"
                      onClick={onResetLearned} title="Forget what the AI learned in this project">Reset</button>
            </div>
            {bars > 0 && <div>Stricter for {bars} label{bars === 1 ? '' : 's'} you often said No to</div>}
            {trusted.length > 0 && <div className="break-words">Marks by itself: {trusted.join(', ')}</div>}
            {fixes.map(([from, to]) => <div key={from} className="break-words">Calls “{from}” → “{to}”</div>)}
          </div>
        )
      })()}

      {!available && (
        <p className="text-xs text-neutral-500">
          {simple ? 'The AI is not available right now. You can still mark objects yourself.' : `Unavailable: ${detail ?? 'status unknown'}`}
        </p>
      )}

      {proposals.length > 0 && (
        <>
          {!simple && (
            <label className="block text-xs text-neutral-600">
              Min confidence: <span className="text-neutral-800">{Math.round(confThreshold * 100)}%</span>
              <input type="range" min={0.05} max={0.95} step={0.05} value={confThreshold}
                     onChange={(e) => setConfThreshold(Number(e.target.value))} className="w-full accent-yellow-400" />
            </label>
          )}
          {visible.length > 0 && (
            <>
              <p className="text-xs text-neutral-700">
                {simple ? 'AI is not sure about these. Are they right?' : `${visible.length} suggestions`}
              </p>
              <div className="flex gap-1.5">
                <button className={`${btnSecondary} flex-1 !px-2 text-xs`} onClick={() => onAccept(visible)}>
                  {simple ? `✓ All right (${visible.length})` : `Accept ${visible.length}`}
                </button>
                <button className={`${btnSecondary} flex-1 !px-2 text-xs`} onClick={() => onReject(visible)}>
                  {simple ? `✕ All wrong` : `Reject ${visible.length}`}
                </button>
              </div>
            </>
          )}
          {!simple && (
            <p className="text-xs text-neutral-500">{proposals.length - visible.length} hidden below threshold.</p>
          )}
          <datalist id="proposal-label-names">
            {labelNames.map((n) => <option key={n} value={n} />)}
          </datalist>
          <ul className="max-h-48 space-y-1 overflow-y-auto">
            {visible.map((p, i) => renaming?.id === p.id ? (
              <li key={p.id} className="flex items-center gap-1 rounded bg-yellow-400/15 px-2 py-1 text-xs">
                <input autoFocus list="proposal-label-names" value={renaming.text} aria-label={`New name for the ${p.label}`}
                       placeholder={`What is it? (AI said ${p.label})`}
                       onChange={(e) => setRenaming({ id: p.id, text: e.target.value })}
                       onKeyDown={(e) => {
                         e.stopPropagation() // typing must not trigger editor shortcuts
                         if (e.key === 'Enter') acceptAs(p, renaming.text)
                         if (e.key === 'Escape') setRenaming(null)
                       }}
                       className="min-w-0 flex-1 rounded border border-neutral-400 bg-white px-1.5 py-0.5 text-neutral-900 outline-none focus:border-neutral-900" />
                <button className="rounded px-1 text-emerald-600 hover:bg-emerald-400/10 disabled:opacity-40"
                        disabled={!renaming.text.trim()} title="Keep the box with this name (Enter)"
                        onClick={() => acceptAs(p, renaming.text)}>✓ Save</button>
                <button className="rounded px-1 text-neutral-600 hover:bg-neutral-200" title="Cancel (Esc)"
                        onClick={() => setRenaming(null)}>Cancel</button>
              </li>
            ) : (
              <li key={p.id} style={{ animationDelay: `${Math.min(i, 12) * 80}ms` }}
                  onClick={() => selectProposal(p.id)}
                  className={`flex animate-fade-up cursor-pointer flex-wrap items-center gap-1.5 rounded px-2 py-1 text-xs ${
                    p.id === selectedProposalId ? 'bg-yellow-400/15' : 'hover:bg-neutral-200'}`}>
                <span className="min-w-0 flex-1 break-words" title={p.label}>{simple ? `Is this a ${p.label}?` : p.label}</span>
                {!simple && <span className="text-neutral-600">{Math.round(p.score * 100)}%</span>}
                <button className={`${ANSWER} text-emerald-700 hover:border-emerald-600 hover:bg-emerald-50`}
                        title="Yes, keep it (A)" aria-label={`Yes, it is a ${p.label}`}
                        onClick={(e) => { e.stopPropagation(); onAccept([p]) }}>{simple ? '✓ Yes' : '✓'}</button>
                <button className={`${ANSWER} text-neutral-800 hover:border-neutral-900 hover:bg-yellow-100`}
                        title="Right box, wrong name: type what it is" aria-label={`Rename the ${p.label}`}
                        onClick={(e) => { e.stopPropagation(); selectProposal(p.id); setRenaming({ id: p.id, text: '' }) }}>
                  {simple ? '✎ Rename' : '✎'}</button>
                <button className={`${ANSWER} text-red-600 hover:border-red-500 hover:bg-red-50`}
                        title="No, remove it (Del)" aria-label="No, remove it"
                        onClick={(e) => { e.stopPropagation(); onReject([p]) }}>{simple ? '✕ No' : '✕'}</button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}

/** Answer button of an "Is this a …?" question: bordered, 28 px tall, easy to see and to hit. */
const ANSWER = 'flex h-7 shrink-0 items-center rounded-md border border-neutral-300 bg-white px-1.5 text-xs font-medium'

function Switch({ on, disabled, onChange, title, hint }: {
  on: boolean
  disabled: boolean
  onChange: (on: boolean) => void
  title: string
  hint: string
}) {
  const active = on && !disabled
  return (
    <label className={`flex items-center justify-between gap-2 rounded-md border border-neutral-200 px-2 py-1.5 text-xs text-neutral-700 ${
      disabled ? 'opacity-50' : 'cursor-pointer'}`}>
      <span>
        {title}
        <span className="block text-[11px] text-neutral-500">{hint}</span>
      </span>
      <input type="checkbox" role="switch" checked={on} disabled={disabled}
             onChange={(e) => onChange(e.target.checked)} className="peer sr-only" />
      <span aria-hidden className={`relative h-5 w-9 shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-yellow-400 ${
        active ? 'ai-gradient' : 'bg-neutral-300'}`}>
        <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform ${
          active ? 'translate-x-[18px]' : 'translate-x-0.5'}`} />
      </span>
    </label>
  )
}
