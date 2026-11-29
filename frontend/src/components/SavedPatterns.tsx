import type { Pattern } from '../api/types'

/**
 * Objects the user taught the AI with ★ (saved patterns). They are shared by every project: an
 * "xbox" remembered here is suggested in any image that shows one, without training.
 * Grouped by name (several examples of one name: different angles help); ✕ forgets one name.
 */
export function SavedPatterns({ patterns, on, onToggle, onForget, onRefresh }: {
  patterns: Pattern[]
  on: boolean
  onToggle: (on: boolean) => void
  onForget: (ids: number[]) => void
  /** Reload from the server (patterns saved in another project or tab). */
  onRefresh: () => void
}) {
  const byName = new Map<string, Pattern[]>()
  for (const p of patterns) {
    const key = p.name.toLowerCase()
    byName.set(key, [...(byName.get(key) ?? []), p])
  }

  return (
    <section className="space-y-1.5" data-tour="patterns">
      <h3 className="flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-neutral-600">
        <span className="flex items-center gap-1.5">
          ★ Saved patterns ({byName.size})
          <button onClick={onRefresh} title="Refresh: load patterns saved elsewhere. Edits of a marked object re-save its pattern by themselves."
                  aria-label="Refresh saved patterns"
                  className="flex h-6 w-6 items-center justify-center rounded-md border border-neutral-300 bg-white text-sm font-normal normal-case text-neutral-800 hover:border-neutral-900 hover:bg-coffee-100">⟳</button>
        </span>
        <label className="flex cursor-pointer items-center gap-1 font-normal normal-case tracking-normal">
          <input type="checkbox" checked={on} onChange={(e) => onToggle(e.target.checked)} className="accent-coffee-400" />
          use here
        </label>
      </h3>
      {byName.size === 0 ? (
        <p className="text-xs text-neutral-500">
          Tap ★ on a marked object and the AI remembers it, in every project. Moving, resizing or renaming that mark later re-saves it.
        </p>
      ) : (
        <ul className="flex flex-wrap gap-1.5">
          {[...byName.values()].map((group) => (
            <li key={group[0].name.toLowerCase()}
                className="flex max-w-full items-center gap-1 rounded-full border border-neutral-300 bg-white py-0.5 pl-2 pr-1 text-xs text-neutral-800">
              <span className="min-w-0 break-words" title={group[0].name}>{group[0].name}</span>
              {group.length > 1 && <span className="text-neutral-500">×{group.length}</span>}
              <button className="rounded-full px-1 text-neutral-500 hover:text-red-600" aria-label={`Forget ${group[0].name}`}
                      title={`Forget "${group[0].name}" (all ${group.length} example${group.length === 1 ? '' : 's'}, in every project)`}
                      onClick={() => onForget(group.map((p) => p.id))}>✕</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
