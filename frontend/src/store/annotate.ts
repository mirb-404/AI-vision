import { create } from 'zustand'
import type { Annotation, BoxGeom, Detection, PromptPoint } from '../api/types'
import { effort } from '../lib/effort'

export type Tool = 'select' | 'box' | 'polygon' | 'smart' | 'erase' | 'pan'

export interface Proposal extends Detection {
  id: string
  /** The AI's name when the user accepted the box under another name (rename in the panel). */
  renamedFrom?: string
}

/** One state in the History list: what changed, when, and the marks after the change. */
export interface HistoryStep {
  id: number
  at: number // Date.now()
  what: string
  annotations: Annotation[]
}

interface AnnotateState {
  annotations: Annotation[]
  past: Annotation[][]
  future: Annotation[][]
  /**
   * Every state this image went through, oldest first, never cut. Undo / redo move along past /
   * future as usual, but a new edit after an undo does not lose the undone states: they stay in
   * this list and can be restored (History panel).
   */
  timeline: HistoryStep[]
  /** Bumped on every user change; the page autosaves when it moves. */
  version: number
  selectedId: string | null
  tool: Tool
  activeLabelId: number | null

  draftPolygon: number[]

  smartPoints: PromptPoint[]
  smartBox: BoxGeom | null
  smartPreview: { polygon: number[]; score: number } | null
  /** Annotation replaced when the smart preview is accepted ("refine box with SAM"). */
  smartReplaceId: string | null
  /** Extend mode: the preview is the replaced mark plus the parts the user taps (double-tap a mark). */
  smartExtend: boolean

  proposals: Proposal[]
  selectedProposalId: string | null
  confThreshold: number

  reset: (annotations: Annotation[]) => void
  setTool: (tool: Tool) => void
  setActiveLabel: (id: number | null) => void
  select: (id: string | null) => void
  add: (items: Annotation[]) => void
  /** Remove one annotation (optional) and add new ones as a single undo step. */
  replace: (removeId: string | null, items: Annotation[]) => void
  update: (id: string, change: Partial<Annotation>) => void
  remove: (id: string) => void
  /** Remove several annotations as one undo step. */
  removeMany: (ids: string[]) => void
  undo: () => void
  redo: () => void
  setDraftPolygon: (points: number[]) => void
  setSmartPrompt: (points: PromptPoint[], box: BoxGeom | null) => void
  setSmartPreview: (preview: { polygon: number[]; score: number } | null) => void
  startRefine: (annotationId: string, box: BoxGeom) => void
  /** Magic select: double-tap a mark, then tap the parts it missed; ✓ merges them into it. */
  startExtend: (annotationId: string) => void
  clearSmart: () => void
  setProposals: (proposals: Proposal[]) => void
  removeProposal: (id: string) => void
  selectProposal: (id: string | null) => void
  setConfThreshold: (v: number) => void
  /** Go back to a History step (recorded as a new step, so the jump itself can be undone). */
  restore: (stepId: number) => void
}

const HISTORY_LIMIT = 100

const plural = (n: number) => `${n} mark${n === 1 ? '' : 's'}`

/** Plain-words summary of a change for the History list. */
function describe(before: Annotation[], after: Annotation[]): string {
  const old = new Map(before.map((a) => [a.id, a]))
  const now = new Set(after.map((a) => a.id))
  const added = after.filter((a) => !old.has(a.id))
  const removed = before.filter((a) => !now.has(a.id)).length
  const changed = after.filter((a) => old.has(a.id) && old.get(a.id) !== a).length
  const ai = added.length && added.every((a) => a.source === 'ai')
  const parts = [
    added.length ? `${ai ? 'AI added' : 'Added'} ${plural(added.length)}` : '',
    removed ? `deleted ${plural(removed)}` : '',
    changed ? `changed ${plural(changed)}` : '',
  ].filter(Boolean)
  const text = parts.join(', ') || 'No change'
  return text[0].toUpperCase() + text.slice(1)
}

const smartCleared = { smartPoints: [], smartBox: null, smartPreview: null, smartReplaceId: null, smartExtend: false }

export const useAnnotate = create<AnnotateState>((set, get) => {
  let stepId = 0
  const step = (what: string, annotations: Annotation[]): HistoryStep => ({ id: ++stepId, at: Date.now(), what, annotations })

  /** Replace annotations and record the previous list for undo and the new state in History. */
  const commit = (next: Annotation[], what?: string) =>
    set((s) => ({
      annotations: next,
      past: [...s.past, s.annotations].slice(-HISTORY_LIMIT),
      future: [],
      version: s.version + 1,
      timeline: [...s.timeline, step(what ?? describe(s.annotations, next), next)].slice(-HISTORY_LIMIT),
    }))

  return {
    annotations: [],
    past: [],
    future: [],
    timeline: [],
    version: 0,
    selectedId: null,
    tool: 'select',
    activeLabelId: null,
    draftPolygon: [],
    ...smartCleared,
    proposals: [],
    selectedProposalId: null,
    confThreshold: 0.35,

    reset: (annotations) =>
      set({ annotations, past: [], future: [], timeline: [step('Opened', annotations)], selectedId: null,
            draftPolygon: [], ...smartCleared,
            proposals: [], selectedProposalId: null }),
    setTool: (tool) => set({ tool, draftPolygon: [], ...smartCleared }),
    setActiveLabel: (activeLabelId) => set({ activeLabelId }),
    select: (selectedId) => set({ selectedId, selectedProposalId: null }),

    add: (items) => commit([...get().annotations, ...items]),
    replace: (removeId, items) =>
      commit([...get().annotations.filter((a) => a.id !== removeId), ...items]),

    update: (id, change) => {
      const before = get().annotations.find((a) => a.id === id)
      if (!before) return
      const source = before.source === 'ai' ? 'ai_edited' : before.source
      const after = { ...before, ...change, source } as Annotation
      commit(get().annotations.map((a) => (a.id === id ? after : a)))
      effort.log('annotation_edited', { source_before: before.source, kind: before.kind,
                                        what: Object.keys(change) }, id)
    },

    removeMany: (ids) => {
      const drop = new Set(ids)
      const removed = get().annotations.filter((a) => drop.has(a.id))
      if (!removed.length) return
      commit(get().annotations.filter((a) => !drop.has(a.id)))
      set({ selectedId: drop.has(get().selectedId ?? '') ? null : get().selectedId })
      for (const a of removed) effort.log('annotation_deleted', { source: a.source, kind: a.kind, bulk: true }, a.id)
    },

    remove: (id) => {
      const target = get().annotations.find((a) => a.id === id)
      if (!target) return
      commit(get().annotations.filter((a) => a.id !== id))
      set({ selectedId: get().selectedId === id ? null : get().selectedId })
      effort.log('annotation_deleted', { source: target.source, kind: target.kind }, id)
    },

    undo: () => {
      const { past, annotations, future, version } = get()
      if (!past.length) return
      set({ annotations: past[past.length - 1], past: past.slice(0, -1), future: [annotations, ...future],
            version: version + 1, selectedId: null })
    },
    restore: (id) => {
      const target = get().timeline.find((t) => t.id === id)
      if (!target || target.annotations === get().annotations) return
      const when = new Date(target.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
      commit(target.annotations, `Went back to ${when}`)
      set({ selectedId: null })
    },
    redo: () => {
      const { past, annotations, future, version } = get()
      if (!future.length) return
      set({ annotations: future[0], future: future.slice(1), past: [...past, annotations],
            version: version + 1, selectedId: null })
    },

    setDraftPolygon: (draftPolygon) => set({ draftPolygon }),
    setSmartPrompt: (smartPoints, smartBox) => set({ smartPoints, smartBox }),
    setSmartPreview: (smartPreview) => set({ smartPreview }),
    startRefine: (annotationId, box) =>
      set({ tool: 'smart', draftPolygon: [], smartPoints: [], smartBox: box, smartPreview: null,
            smartReplaceId: annotationId, smartExtend: false }),
    startExtend: (annotationId) =>
      set({ tool: 'smart', draftPolygon: [], smartPoints: [], smartBox: null, smartPreview: null,
            smartReplaceId: annotationId, smartExtend: true, selectedId: annotationId }),
    clearSmart: () => set(smartCleared),

    setProposals: (proposals) => set({ proposals, selectedProposalId: null }),
    removeProposal: (id) =>
      set((s) => ({ proposals: s.proposals.filter((p) => p.id !== id),
                    selectedProposalId: s.selectedProposalId === id ? null : s.selectedProposalId })),
    selectProposal: (selectedProposalId) => set({ selectedProposalId, selectedId: null }),
    setConfThreshold: (confThreshold) => set({ confThreshold }),
  }
})
