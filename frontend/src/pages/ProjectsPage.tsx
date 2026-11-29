import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { api } from '../api/client'
import type { Project } from '../api/types'
import { HeroDemo } from '../components/HeroDemo'
import { BRAND } from '../lib/brand'
import { accentCycle, btnPrimary, card, input } from '../lib/ui'

export function ProjectsPage() {
  const [projects, setProjects] = useState<Project[] | null>(null)
  const [name, setName] = useState('')
  const [error, setError] = useState<string | null>(null)
  const navigate = useNavigate()

  useEffect(() => {
    api.listProjects().then(setProjects).catch((e) => setError(e.message))
  }, [])

  const create = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!name.trim()) return
    try {
      const p = await api.createProject(name.trim())
      navigate(`/projects/${p.id}`)
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <div className="space-y-6">
      <section className="grid items-center gap-6 py-2 md:grid-cols-2 [&>*]:min-w-0">
        <div className="space-y-3">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-ink-500">{BRAND}</p>
          <h1 className="text-4xl leading-tight sm:text-5xl">The AI marks it.<br /><em>You check it.</em></h1>
          <p className="max-w-md text-neutral-600">
            Upload any images, name what you are looking for, and let the AI do the first pass: boxes, exact
            outlines and look-alikes across every image. You answer Yes, No or Rename, then export a dataset
            for any training tool.
          </p>
        </div>
        <div className="flex justify-center md:justify-end"><HeroDemo /></div>
      </section>

      <div>
        <h2 className="text-2xl font-semibold">Projects</h2>
        <p className="text-sm text-neutral-600">A project holds images, label classes and their annotations.</p>
      </div>

      <form onSubmit={create} className="flex gap-2">
        <input className={`${input} w-72 min-w-0 flex-1 sm:flex-none`} placeholder="New project name" value={name}
               onChange={(e) => setName(e.target.value)} maxLength={200} />
        <button className={`${btnPrimary} shrink-0`} disabled={!name.trim()}>Create project</button>
      </form>

      {error && <p className="text-sm text-red-600">{error}</p>}

      {projects === null ? (
        <p className="text-neutral-600">Loading…</p>
      ) : projects.length === 0 ? (
        <p className="text-neutral-600">No projects yet. Create one above.</p>
      ) : (
        <div className="grid [&>*]:min-w-0 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {projects.map((p) => (
            <Link key={p.id} to={`/projects/${p.id}`} className={`${card} ${accentCycle[p.id % accentCycle.length]} p-4 transition hover:-translate-y-0.5 hover:shadow-lg`}>
              <div className="font-medium">{p.name}</div>
              <div className="mt-2 text-sm text-neutral-600">
                {p.image_count} images · {p.done_count} done · {p.annotation_count} annotations
              </div>
              <div className="mt-3 h-1.5 overflow-hidden rounded bg-neutral-200">
                <div className="h-full bg-emerald-500"
                     style={{ width: `${p.image_count ? (100 * p.done_count) / p.image_count : 0}%` }} />
              </div>
            </Link>
          ))}
        </div>
      )}
    </div>
  )
}
