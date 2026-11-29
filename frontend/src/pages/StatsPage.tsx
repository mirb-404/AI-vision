import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router'
import { api } from '../api/client'
import type { Mode, Scorecard, ScoreCounts, Stats, Summary } from '../api/types'
import { accentCycle, btnSecondary, card, fmt } from '../lib/ui'

const pct = (v: number | null) => (v == null ? '–' : `${Math.round(v * 100)}%`)
const range = (s: Summary, digits = 1) => (s.n ? `${fmt(s.q1, digits)}–${fmt(s.q3, digits)}` : '–')

export function StatsPage() {
  const projectId = Number(useParams().projectId)
  const [stats, setStats] = useState<Stats | null>(null)
  const [card_, setCard] = useState<Scorecard | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.stats(projectId).then(setStats).catch((e) => setError(e.message))
    api.scorecard(projectId).then(setCard).catch(() => setCard(null))
  }, [projectId])

  if (error) return <p className="text-red-600">{error}</p>
  if (!stats) return <p className="text-neutral-600">Loading…</p>

  const modes: Mode[] = ['manual', 'ai']
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <Link to={`/projects/${projectId}`} className="text-sm text-neutral-600 hover:text-neutral-800">← Project</Link>
          <h1 className="text-2xl font-semibold">Effort: manual vs AI-assisted</h1>
          <p className="max-w-2xl text-sm text-neutral-600">
            Time per object is the time between consecutive finished objects on an image (the first is timed from
            opening the image), including corrections. Compare at matched label quality before claiming a saving.
          </p>
        </div>
        <a className={btnSecondary} href={api.eventsCsvUrl(projectId)}>Download raw events (CSV)</a>
      </div>

      <div className="grid [&>*]:min-w-0 gap-3 sm:grid-cols-3">
        <Kpi title="Speed-up (median s/object)" value={stats.speed_up_median ? `${stats.speed_up_median.toFixed(2)}×` : '–'}
             hint="manual median ÷ AI median" />
        <Kpi title="Proposal accept rate" value={pct(stats.proposals.accept_rate)}
             hint={`${stats.proposals.accepted} accepted / ${stats.proposals.reviewed} reviewed`} />
        <Kpi title="Accepted AI labels later edited" value={pct(stats.proposals.edit_rate)}
             hint={`${stats.proposals.edited_after_accept} edits, ${stats.proposals.deleted_after_accept} deletions`} />
      </div>

      <section className={`${card} overflow-x-auto`}>
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase text-neutral-600">
            <tr className="border-b border-neutral-300">
              <th className="p-3">Mode</th><th className="p-3">Sessions</th><th className="p-3">Objects</th>
              <th className="p-3">Median s/object</th><th className="p-3">IQR</th>
              <th className="p-3">Median clicks/object</th><th className="p-3">Objects by tool</th>
            </tr>
          </thead>
          <tbody>
            {modes.map((m) => {
              const s = stats.per_mode[m]
              return (
                <tr key={m} className="border-b border-neutral-300/60 last:border-0">
                  <td className="p-3 font-medium">{m === 'ai' ? 'AI-assisted' : 'Manual'}</td>
                  <td className="p-3">{s.sessions}</td>
                  <td className="p-3">{s.objects}</td>
                  <td className="p-3">{fmt(s.seconds_per_object.median)}</td>
                  <td className="p-3 text-neutral-600">{range(s.seconds_per_object)}</td>
                  <td className="p-3">{fmt(s.clicks_per_object.median)}</td>
                  <td className="p-3 text-neutral-600">
                    {Object.entries(s.by_tool).map(([t, n]) => `${t}: ${n}`).join(', ') || '–'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </section>

      {card_ && <ModelQualitySection projectId={projectId} data={card_} />}
      {card_ && <ScorecardSection projectId={projectId} data={card_} />}
      <ReportChecklist projectId={projectId} stats={stats} data={card_} />

      <section className={`${card} overflow-x-auto`}>
        <h2 className="p-3 pb-0 font-medium">Model latency (server-side, ms)</h2>
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase text-neutral-600">
            <tr className="border-b border-neutral-300">
              <th className="p-3">Model / stage</th><th className="p-3">Calls</th><th className="p-3">Median</th>
              <th className="p-3">IQR</th><th className="p-3">Mean</th>
            </tr>
          </thead>
          <tbody>
            {Object.keys(stats.inference_ms).length === 0 && (
              <tr><td className="p-3 text-neutral-500" colSpan={5}>No model calls yet.</td></tr>
            )}
            {Object.entries(stats.inference_ms).map(([k, s]) => (
              <tr key={k} className="border-b border-neutral-300/60 last:border-0">
                <td className="p-3">{k}</td><td className="p-3">{s.n}</td><td className="p-3">{fmt(s.median)}</td>
                <td className="p-3 text-neutral-600">{range(s)}</td><td className="p-3">{fmt(s.mean)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  )
}

/** AI labels judged against the user's final labels: kept, fixed, removed, and what the user drew. */
function ScorecardSection({ projectId, data }: { projectId: number; data: Scorecard }) {
  const rows: [string, ScoreCounts][] = [['All labels', data.total], ...Object.entries(data.per_label)]
  return (
    <section className={`${card} overflow-x-auto`}>
      <div className="flex flex-wrap items-start justify-between gap-2 p-3 pb-0">
        <div>
          <h2 className="font-medium"><span className="ai-text">✦</span> AI scorecard</h2>
          <p className="max-w-2xl text-xs text-neutral-500">
            The AI&apos;s labels compared with your final labels on {data.images} image{data.images === 1 ? '' : 's'} ({data.images_scope}).
            Precision: AI labels you kept. Recall: objects the AI found. Exactly right: kept with no change.
          </p>
        </div>
        <a className={btnSecondary} href={api.scorecardUrl(projectId)}>Download scorecard (JSON)</a>
      </div>
      <table className="w-full text-sm">
        <thead className="text-left text-xs uppercase text-neutral-600">
          <tr className="border-b border-neutral-300">
            <th className="p-3">Label</th><th className="p-3">Kept</th><th className="p-3">Fixed</th>
            <th className="p-3">Removed</th><th className="p-3">Drawn by you</th>
            <th className="p-3">Precision</th><th className="p-3">Recall</th><th className="p-3">Exactly right</th>
          </tr>
        </thead>
        <tbody>
          {data.images === 0 && (
            <tr><td className="p-3 text-neutral-500" colSpan={8}>No AI labels reviewed yet.</td></tr>
          )}
          {data.images > 0 && rows.map(([name, c], i) => (
            <tr key={name} className={`border-b border-neutral-300/60 last:border-0 ${i === 0 ? 'font-medium' : ''}`}>
              <td className="p-3">{name}</td><td className="p-3">{c.ai_kept}</td><td className="p-3">{c.ai_fixed}</td>
              <td className="p-3">{c.ai_removed}</td><td className="p-3">{c.hand}</td>
              <td className="p-3">{pct(c.precision)}</td><td className="p-3">{pct(c.recall)}</td>
              <td className="p-3">{pct(c.exact_share)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

/** Model quality from the app's own log: mAP@0.5 and mean IoU, plus the worst images. */
function ModelQualitySection({ projectId, data }: { projectId: number; data: Scorecard }) {
  const q = data.model_quality
  const labels = Object.entries(q.per_label).filter(([, v]) => v.ap50 != null)
  return (
    <section className={`${card} space-y-3 p-4`}>
      <div>
        <h2 className="font-medium">Model quality</h2>
        <p className="max-w-3xl text-xs text-neutral-500">
          Every AI suggestion (accepted or rejected) against your final, checked labels. mAP@0.5: a suggestion counts as
          right when it has the same name and overlaps a final label by IoU ≥ 0.5. Mean IoU: how close accepted AI boxes
          were to the box after your corrections.
        </p>
      </div>
      <div className="grid [&>*]:min-w-0 gap-3 sm:grid-cols-3">
        <Kpi title="mAP@0.5" value={pct(q.map50)} hint={`${q.suggestions} suggestions vs ${q.truths} final labels`} />
        <Kpi title="Mean IoU (accepted AI boxes)" value={q.mean_iou == null ? '–' : q.mean_iou.toFixed(2)} hint={`${q.iou_pairs} boxes`} />
        <Kpi title="Images reviewed" value={String(data.images)} hint={data.images_scope} />
      </div>
      {labels.length > 0 && (
        <div className="flex flex-wrap gap-1.5 text-xs">
          {labels.map(([name, v]) => (
            <span key={name} className="rounded-md border border-neutral-400 bg-white px-2 py-1">
              {name}: AP {pct(v.ap50)} <span className="text-neutral-500">({v.truths})</span>
            </span>
          ))}
        </div>
      )}
      <div>
        <h3 className="text-sm font-medium">Failure cases</h3>
        {data.failure_cases.length === 0 ? (
          <p className="text-xs text-neutral-500">None yet: no AI label was deleted and nothing was missed.</p>
        ) : (
          <ul className="mt-1 space-y-1 text-sm">
            {data.failure_cases.map((f) => (
              <li key={f.image_id} className="flex flex-wrap items-center gap-2">
                <Link className="underline underline-offset-4 hover:text-neutral-950" to={`/projects/${projectId}/annotate/${f.image_id}`}>
                  {f.filename}
                </Link>
                <span className="text-xs text-neutral-600">{f.wrong} wrong · {f.missed} missed · {f.right} right</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  )
}

/** What the submission asks for, and where this page (or the repo) has it. */
function ReportChecklist({ projectId, stats, data }: { projectId: number; stats: Stats; data: Scorecard | null }) {
  const effortReady = stats.per_mode.manual.objects > 0 && stats.per_mode.ai.objects > 0
  const items: { done: boolean; title: string; where: string }[] = [
    { done: !!data && data.model_quality.map50 != null, title: 'Model quality (mAP, IoU)', where: 'Model quality above; Magic select clicks: evaluation/noc_benchmark.py' },
    { done: effortReady, title: 'Effort saved: manual vs assisted', where: 'Label some images in a Manual session and some AI-assisted; table above' },
    { done: !!data && data.failure_cases.length > 0, title: 'Failure cases', where: 'Failure cases above (open each one for a screenshot)' },
    { done: true, title: 'Exported dataset with images', where: 'Project page → Export dataset (COCO + YOLO + VOC)' },
    { done: true, title: 'Reproduce the evaluation', where: 'evaluation/collect_metrics.py bundles stats, scorecard and events' },
  ]
  return (
    <section className={`${card} space-y-2 p-4`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-medium">Evaluation for the report</h2>
        <div className="flex gap-2">
          <a className={btnSecondary} href={api.scorecardUrl(projectId)}>Scorecard (JSON)</a>
          <a className={btnSecondary} href={api.eventsCsvUrl(projectId)}>Raw events (CSV)</a>
        </div>
      </div>
      <ul className="space-y-1.5 text-sm">
        {items.map((it) => (
          <li key={it.title} className="flex gap-2">
            <span className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs ${
              it.done ? 'bg-emerald-600 text-white' : 'border border-neutral-400 text-neutral-400'}`}>{it.done ? '✓' : ''}</span>
            <span><span className="font-medium">{it.title}</span> <span className="text-neutral-600">· {it.where}</span></span>
          </li>
        ))}
      </ul>
    </section>
  )
}

function Kpi({ title, value, hint }: { title: string; value: string; hint: string }) {
  return (
    <div className={`${card} ${accentCycle[[...title].reduce((n, c) => n + c.charCodeAt(0), 0) % accentCycle.length]} p-4`}>
      <div className="text-xs text-neutral-600">{title}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      <div className="mt-1 text-xs text-neutral-500">{hint}</div>
    </div>
  )
}
