import type { Annotation, BoxGeom, PolygonGeom } from '../api/types'

/** Random id that also works on plain-HTTP origins (crypto.randomUUID needs a secure context). */
export function uid(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(12))
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)

export function normalizeBox(x1: number, y1: number, x2: number, y2: number): BoxGeom {
  return { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1) }
}

/** Axis-aligned bounding box of a box or polygon annotation. */
export function boundingBox(a: Annotation): BoxGeom {
  if (a.kind === 'box') return a.geometry
  const p = a.geometry.points
  const xs = p.filter((_, i) => i % 2 === 0)
  const ys = p.filter((_, i) => i % 2 === 1)
  return normalizeBox(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys))
}

export function boxIou(a: BoxGeom, b: BoxGeom): number {
  const iw = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x))
  const ih = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y))
  const inter = iw * ih
  const union = a.w * a.h + b.w * b.h - inter
  return union > 0 ? inter / union : 0
}

export function vertexCount(a: Annotation): number {
  return a.kind === 'box' ? 2 : a.geometry.points.length / 2
}

export const LABEL_COLORS = [
  '#ef4444', '#3b82f6', '#22c55e', '#eab308', '#a855f7',
  '#f97316', '#06b6d4', '#ec4899', '#84cc16', '#6366f1',
]

export function nextColor(used: string[]): string {
  return LABEL_COLORS.find((c) => !used.includes(c)) ?? LABEL_COLORS[used.length % LABEL_COLORS.length]
}

// "Once an area is marked, the AI does not mark it again". Same rule as is_duplicate in
// backend/app/routes/ai.py (keep the two in sync).
const SAME_OBJECT_IOU = 0.6 // any label: this much overlap = the same object
const SAME_LABEL_INSIDE = 0.6 // same label: mostly inside (or mostly covering) a marked box = duplicate

function intersection(a: BoxGeom, b: BoxGeom): number {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y)
  return w > 0 && h > 0 ? w * h : 0
}

/**
 * True when `box` would mark an area that is already marked: the same object under any label
 * (IoU >= 0.6), or, for the same label, a box mostly inside a marked one or mostly covering one.
 * A different label inside a big box is kept (a boat in front of a marked building).
 */
export function isDuplicate(box: BoxGeom, labelId: number | null, marked: Annotation[]): boolean {
  const area = Math.max(box.w * box.h, 1e-6)
  return marked.some((a) => {
    const m = boundingBox(a)
    if (boxIou(m, box) >= SAME_OBJECT_IOU) return true
    if (labelId == null || a.label_id !== labelId) return false
    const inter = intersection(m, box)
    return inter / area >= SAME_LABEL_INSIDE || inter / Math.max(m.w * m.h, 1e-6) >= SAME_LABEL_INSIDE
  })
}

/** Smallest box containing both boxes. */
export function unionBox(a: BoxGeom, b: BoxGeom): BoxGeom {
  const x = Math.min(a.x, b.x)
  const y = Math.min(a.y, b.y)
  return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y }
}

/**
 * Outlines (polygon marks) overlapping `box`, as flat point lists, for SAM's `exclude`: a new
 * outline does not take pixels another outline already owns (a rider is not part of the horse).
 * Boxes are not passed: a rectangle also covers background, so cutting it out would cut the object.
 */
export function outlinesOver(box: BoxGeom, marks: Annotation[], skipId?: string | null): number[][] {
  return marks
    .filter((a) => a.kind === 'polygon' && a.id !== skipId && boxIou(box, boundingBox(a)) > 0)
    .map((a) => (a.geometry as PolygonGeom).points)
}

/** Ray-casting point-in-polygon test on a flat [x0, y0, x1, y1, ...] list. */
function insidePolygon(x: number, y: number, pts: number[]): boolean {
  let inside = false
  for (let i = 0, j = pts.length - 2; i < pts.length; j = i, i += 2) {
    const [xi, yi, xj, yj] = [pts[i], pts[i + 1], pts[j], pts[j + 1]]
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

/** The mark under a point (the smallest one when marks are nested), or null. */
export function markAt(x: number, y: number, marks: Annotation[]): Annotation | null {
  let best: Annotation | null = null
  let bestArea = Infinity
  for (const a of marks) {
    const b = boundingBox(a)
    if (x < b.x || y < b.y || x > b.x + b.w || y > b.y + b.h) continue
    if (a.kind === 'polygon' && !insidePolygon(x, y, (a.geometry as PolygonGeom).points)) continue
    if (b.w * b.h < bestArea) [best, bestArea] = [a, b.w * b.h]
  }
  return best
}

/** A mark's outline as flat points (a box becomes its rectangle). */
export function outlineOf(a: Annotation): number[] {
  if (a.kind === 'polygon') return (a.geometry as PolygonGeom).points
  const g = a.geometry as BoxGeom
  return [g.x, g.y, g.x + g.w, g.y, g.x + g.w, g.y + g.h, g.x, g.y + g.h]
}
