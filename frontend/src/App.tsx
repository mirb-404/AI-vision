import { Link, Route, Routes, useLocation } from 'react-router'
import { BRAND, TAGLINE } from './lib/brand'
import { Intro } from './components/Intro'
import { AnnotatePage } from './pages/AnnotatePage'
import { ProjectPage } from './pages/ProjectPage'
import { ProjectsPage } from './pages/ProjectsPage'
import { StatsPage } from './pages/StatsPage'

document.title = BRAND

function Shell({ children }: { children: React.ReactNode }) {
  const { pathname } = useLocation()
  return (
    <div className="min-h-full">
      <header className="glass-dark sticky top-0 z-20 border-b border-white/10">
        <div className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-3">
          <Link to="/" className="flex items-center gap-2.5 font-display text-2xl font-light italic tracking-tight text-coffee-100">
            <span className="flex h-8 w-8 items-center justify-center rounded-full bg-coffee-400 text-sm not-italic text-coffee-900">✦</span>
            {BRAND}
          </Link>
          <span className="hidden text-xs uppercase tracking-[0.18em] text-coffee-300/80 sm:inline">{TAGLINE}</span>
        </div>
      </header>
      {/* Keyed by path so each page fades in on navigation. */}
      <main key={pathname} className="mx-auto max-w-6xl animate-fade-up px-4 py-6">{children}</main>
    </div>
  )
}

export function App() {
  return (
    <>
    <Intro />
    <Routes>
      <Route path="/" element={<Shell><ProjectsPage /></Shell>} />
      <Route path="/projects/:projectId" element={<Shell><ProjectPage /></Shell>} />
      <Route path="/projects/:projectId/stats" element={<Shell><StatsPage /></Shell>} />
      {/* Annotation view is full-screen, no shell. */}
      <Route path="/projects/:projectId/annotate/:imageId" element={<AnnotatePage />} />
      <Route path="*" element={<Shell><p className="text-neutral-600">Page not found. <Link className="text-neutral-800 underline underline-offset-4" to="/">Go home</Link></p></Shell>} />
    </Routes>
    </>
  )
}
