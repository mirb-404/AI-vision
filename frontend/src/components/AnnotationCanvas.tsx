import type Konva from 'konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Circle, Image as KImage, Label as KLabel, Layer, Line, Rect, Stage, Tag, Text, Transformer } from 'react-konva'
import type { BoxGeom, Label, PolygonGeom } from '../api/types'
import { effort } from '../lib/effort'
import { boundingBox, clamp, markAt, normalizeBox } from '../lib/geometry'
import { useAnnotate } from '../store/annotate'

interface Props {
  imageUrl: string
  imageWidth: number
  imageHeight: number
  labels: Label[]
  onCreate: (kind: 'box', geometry: BoxGeom, tool: string) => void
  onCreatePolygon: (geometry: PolygonGeom) => void
  /** Shift + drag a box over a mark: grow that mark to cover the new box too. */
  onGrow?: (targetId: string, box: BoxGeom) => void
}

type Pt = { x: number; y: number }

const PROPOSAL_COLOR = '#f0b48a' // warm latte-orange: stands out on photos
const SMART_COLOR = '#22d3ee'

export function AnnotationCanvas({ imageUrl, imageWidth, imageHeight, labels, onCreate, onCreatePolygon, onGrow }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<Konva.Stage>(null)
  const trRef = useRef<Konva.Transformer>(null)
  const smartDown = useRef<(Pt & { button: number }) | null>(null)
  const growing = useRef(false) // Shift held when the box drag started

  const [size, setSize] = useState({ w: 800, h: 600 })
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const [drag, setDrag] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null)
  const [cursor, setCursor] = useState<Pt | null>(null)
  const [vertexDrag, setVertexDrag] = useState<{ id: string; idx: number; x: number; y: number } | null>(null)
  const [hoverId, setHoverId] = useState<string | null>(null) // eraser: mark under the pointer

  const s = useAnnotate()
  const { tool, annotations, selectedId, draftPolygon, proposals, selectedProposalId, confThreshold } = s
  const labelById = useMemo(() => new Map(labels.map((l) => [l.id, l])), [labels])
  const k = 1 / view.scale // converts screen pixels to image pixels for stroke widths, radii

  // Track container size.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) =>
      setSize({ w: Math.max(100, entry.contentRect.width), h: Math.max(100, entry.contentRect.height) }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Load the image element.
  useEffect(() => {
    setImg(null)
    const el = new window.Image()
    el.onload = () => setImg(el)
    el.src = imageUrl
    return () => {
      el.onload = null
    }
  }, [imageUrl])

  const fit = useCallback(() => {
    const scale = Math.min(size.w / imageWidth, size.h / imageHeight) * 0.95
    setView({ scale, x: (size.w - imageWidth * scale) / 2, y: (size.h - imageHeight * scale) / 2 })
  }, [size.w, size.h, imageWidth, imageHeight])

  useEffect(fit, [fit, imageUrl])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea, select')) return
      if (e.key === 'f') fit()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [fit])

  // Attach the resize handles to the selected box.
  useEffect(() => {
    const tr = trRef.current
    if (!tr) return
    const sel = annotations.find((a) => a.id === selectedId)
    const node = sel?.kind === 'box' && tool === 'select' ? stageRef.current?.findOne(`#ann-${sel.id}`) : null
    tr.nodes(node ? [node] : [])
    tr.getLayer()?.batchDraw()
  }, [annotations, selectedId, tool])

  /** Pointer position in image pixels, clamped to the image. */
  const pointer = (): Pt | null => {
    const p = stageRef.current?.getRelativePointerPosition()
    if (!p) return null
    return { x: clamp(p.x, 0, imageWidth), y: clamp(p.y, 0, imageHeight) }
  }

  /** Zoom by `factor` around screen point `at` (default: canvas centre). */
  const zoom = (factor: number, at: Pt = { x: size.w / 2, y: size.h / 2 }) => {
    const scale = clamp(view.scale * factor, 0.05, 40)
    const mx = (at.x - view.x) / view.scale
    const my = (at.y - view.y) / view.scale
    setView({ scale, x: at.x - mx * scale, y: at.y - my * scale })
  }

  const onWheel = (e: KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const ptr = stageRef.current?.getPointerPosition()
    if (ptr) zoom(e.evt.deltaY > 0 ? 1 / 1.15 : 1.15, ptr)
  }

  const isBackground = (target: Konva.Node) => target === stageRef.current || target.name() === 'background'

  const onPointerDown = (e: KonvaEventObject<PointerEvent>) => {
    if (tool === 'pan' || e.evt.button === 1) return
    effort.click()
    const p = pointer()
    if (!p) return
    const button = e.evt.button
    if (tool === 'box' && button === 0) {
      growing.current = e.evt.shiftKey
      setDrag({ x1: p.x, y1: p.y, x2: p.x, y2: p.y })
    } else if (tool === 'polygon' && button === 0) {
      const pts = draftPolygon
      const nearFirst = pts.length >= 6 && Math.hypot(p.x - pts[0], p.y - pts[1]) < 10 * k
      if (nearFirst) {
        onCreatePolygon({ points: pts })
      } else {
        s.setDraftPolygon([...pts, p.x, p.y])
      }
    } else if (tool === 'smart') {
      smartDown.current = { ...p, button }
      if (button === 0) setDrag({ x1: p.x, y1: p.y, x2: p.x, y2: p.y })
    } else if (tool === 'select' && isBackground(e.target)) {
      s.select(null)
    }
  }

  const onPointerMove = () => {
    const p = pointer()
    if (!p) return
    if (tool === 'polygon') setCursor(p)
    if (drag) setDrag({ ...drag, x2: p.x, y2: p.y })
  }

  const onPointerUp = (e: KonvaEventObject<PointerEvent>) => {
    if (tool === 'box' && drag) {
      const b = normalizeBox(drag.x1, drag.y1, drag.x2, drag.y2)
      setDrag(null)
      if (b.w / k <= 4 || b.h / k <= 4) return
      // Shift + drag: grow the mark under the new box (the selected one first, else the one it
      // overlaps most) instead of adding a second mark for the same object.
      const target = growing.current && onGrow ? growTarget(b) : null
      if (target) onGrow!(target, b)
      else onCreate('box', b, 'box')
    } else if (tool === 'smart' && smartDown.current) {
      const down = smartDown.current
      smartDown.current = null
      const current = drag
      setDrag(null)
      const isBox = current && down.button === 0 &&
        (Math.abs(current.x2 - current.x1) / k > 5 || Math.abs(current.y2 - current.y1) / k > 5)
      if (isBox) {
        s.setSmartPrompt(s.smartPoints, normalizeBox(current.x1, current.y1, current.x2, current.y2))
      } else {
        const label = down.button === 2 || e.evt.altKey ? 0 : 1
        s.setSmartPrompt([...s.smartPoints, { x: down.x, y: down.y, label }], s.smartBox)
      }
    }
  }

  // Magic select: double-tap a mark to extend it (then tap the parts it missed).
  const onDoubleTap = () => {
    if (tool !== 'smart') return
    const p = pointer()
    const target = p && markAt(p.x, p.y, s.annotations)
    if (target) s.startExtend(target.id) // also clears the two points the double tap just added
  }

  const onStageDragEnd = (e: KonvaEventObject<DragEvent>) => {
    if (e.target === stageRef.current) setView((v) => ({ ...v, x: e.target.x(), y: e.target.y() }))
  }

  const growTarget = (b: BoxGeom): string | null => {
    const overlap = (a: (typeof annotations)[number]) => {
      const m = boundingBox(a)
      const w = Math.min(m.x + m.w, b.x + b.w) - Math.max(m.x, b.x)
      const h = Math.min(m.y + m.h, b.y + b.h) - Math.max(m.y, b.y)
      return w > 0 && h > 0 ? w * h : 0
    }
    const sel = annotations.find((a) => a.id === selectedId)
    if (sel && overlap(sel) > 0) return sel.id
    let best: string | null = null
    let most = 0
    for (const a of annotations) {
      const o = overlap(a)
      if (o > most) { most = o; best = a.id }
    }
    return best
  }

  const selectShape = (id: string) => (e: KonvaEventObject<PointerEvent>) => {
    if (tool === 'erase') {
      e.cancelBubble = true
      effort.click()
      s.remove(id)
      setHoverId(null)
      return
    }
    if (tool !== 'select') return
    e.cancelBubble = true
    effort.click()
    s.select(id)
  }

  const visibleProposals = proposals.filter((p) => p.score >= confThreshold)
  const cursorStyle = tool === 'pan' ? 'grab' : tool === 'select' ? 'default' : tool === 'erase' ? 'pointer' : 'crosshair'
  const fontSize = 13.5 * k

  return (
    <div ref={containerRef} className="relative h-full w-full touch-none select-none overflow-hidden bg-neutral-900"
         style={{ cursor: cursorStyle }}>
      <Stage
        ref={stageRef}
        width={size.w}
        height={size.h}
        x={view.x}
        y={view.y}
        scaleX={view.scale}
        scaleY={view.scale}
        draggable={tool === 'pan'}
        onDragEnd={onStageDragEnd}
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onDblClick={onDoubleTap}
        onDblTap={onDoubleTap}
        onPointerUp={onPointerUp}
        onContextMenu={(e) => e.evt.preventDefault()}
      >
        <Layer>
          {img && <KImage image={img} width={imageWidth} height={imageHeight} name="background" />}
        </Layer>

        <Layer>
          {annotations.map((a) => {
            const doomed = tool === 'erase' && a.id === hoverId // eraser: this mark goes on tap
            const color = doomed ? '#dc2626' : labelById.get(a.label_id)?.color ?? '#94a3b8'
            const selected = a.id === selectedId || doomed
            const hover = {
              onPointerEnter: () => tool === 'erase' && setHoverId(a.id),
              onPointerLeave: () => setHoverId((h) => (h === a.id ? null : h)),
            }
            const strokeWidth = (selected ? 4 : 3) * k
            const dash = a.source === 'ai' ? [6 * k, 3 * k] : undefined
            if (a.kind === 'box') {
              const g = a.geometry
              return (
                <Rect
                  key={a.id}
                  id={`ann-${a.id}`}
                  x={g.x} y={g.y} width={g.w} height={g.h}
                  stroke={color} strokeWidth={strokeWidth} dash={dash}
                  fill={color + (selected ? '66' : '40')}
                  listening={tool === 'select' || tool === 'erase'}
                  draggable={tool === 'select' && selected}
                  onPointerDown={selectShape(a.id)}
                  {...hover}
                  onDragEnd={(e) => s.update(a.id, { geometry: { ...g, x: e.target.x(), y: e.target.y() } })}
                  onTransformEnd={(e) => {
                    const node = e.target
                    const w = Math.max(1, node.width() * node.scaleX())
                    const h = Math.max(1, node.height() * node.scaleY())
                    node.scale({ x: 1, y: 1 })
                    s.update(a.id, { geometry: { x: node.x(), y: node.y(), w, h } })
                  }}
                />
              )
            }
            let points = a.geometry.points
            if (vertexDrag?.id === a.id) {
              points = [...points]
              points[vertexDrag.idx * 2] = vertexDrag.x
              points[vertexDrag.idx * 2 + 1] = vertexDrag.y
            }
            return (
              <Line
                key={a.id}
                id={`ann-${a.id}`}
                points={points}
                closed
                stroke={color} strokeWidth={strokeWidth} dash={dash}
                fill={color + (selected ? '66' : '40')}
                listening={tool === 'select' || tool === 'erase'}
                draggable={tool === 'select' && selected}
                onPointerDown={selectShape(a.id)}
                {...hover}
                onDragEnd={(e) => {
                  const dx = e.target.x()
                  const dy = e.target.y()
                  e.target.position({ x: 0, y: 0 })
                  s.update(a.id, { geometry: { points: points.map((v, i) => v + (i % 2 ? dy : dx)) } })
                }}
              />
            )
          })}

          {/* Label name pill above each annotation: solid label colour, readable on any image. */}
          {annotations.map((a) => {
            const label = labelById.get(a.label_id)
            let x: number, y: number
            if (a.kind === 'box') {
              x = a.geometry.x
              y = a.geometry.y
            } else {
              const pts = a.geometry.points
              x = Math.min(...pts.filter((_, i) => i % 2 === 0))
              y = Math.min(...pts.filter((_, i) => i % 2 === 1))
            }
            const tagHeight = fontSize + 6 * k
            return (
              <KLabel key={`lt-${a.id}`} x={x} y={y < tagHeight ? y : y - tagHeight} listening={false}>
                <Tag fill={label?.color ?? '#94a3b8'} cornerRadius={3 * k} opacity={0.9} />
                <Text text={label?.name ?? '?'} fontSize={fontSize} fontStyle="600" fontFamily="Archivo Variable, sans-serif" fill="#fff"
                      padding={3 * k} shadowColor="#000" shadowBlur={2 * k} shadowOpacity={0.6} />
              </KLabel>
            )
          })}

          {/* Vertex handles of the selected polygon. Alt+click removes a vertex. */}
          {tool === 'select' && (() => {
            const sel = annotations.find((a) => a.id === selectedId)
            if (sel?.kind !== 'polygon') return null
            const pts = sel.geometry.points
            return Array.from({ length: pts.length / 2 }, (_, i) => (
              <Circle
                key={`v-${i}`}
                x={vertexDrag?.id === sel.id && vertexDrag.idx === i ? vertexDrag.x : pts[i * 2]}
                y={vertexDrag?.id === sel.id && vertexDrag.idx === i ? vertexDrag.y : pts[i * 2 + 1]}
                radius={5 * k}
                fill="#fff" stroke="#0f172a" strokeWidth={1.5 * k}
                draggable
                onPointerDown={(e) => {
                  e.cancelBubble = true
                  effort.click()
                  if (e.evt.altKey && pts.length > 6) {
                    s.update(sel.id, { geometry: { points: pts.filter((_, j) => Math.floor(j / 2) !== i) } })
                  }
                }}
                onDragMove={(e) => setVertexDrag({ id: sel.id, idx: i, x: e.target.x(), y: e.target.y() })}
                onDragEnd={(e) => {
                  const next = [...pts]
                  next[i * 2] = clamp(e.target.x(), 0, imageWidth)
                  next[i * 2 + 1] = clamp(e.target.y(), 0, imageHeight)
                  setVertexDrag(null)
                  s.update(sel.id, { geometry: { points: next } })
                }}
              />
            ))
          })()}

          <Transformer ref={trRef} rotateEnabled={false} keepRatio={false} ignoreStroke flipEnabled={false} />
        </Layer>

        {/* Detector proposals, AI previews and drafts. */}
        <Layer>
          {visibleProposals.map((p) => {
            const selected = p.id === selectedProposalId
            return (
              <Rect
                key={p.id}
                x={p.box.x} y={p.box.y} width={p.box.w} height={p.box.h}
                stroke={PROPOSAL_COLOR} strokeWidth={(selected ? 3 : 1.5) * k} dash={[8 * k, 4 * k]}
                fill={selected ? PROPOSAL_COLOR + '33' : undefined}
                listening={tool === 'select'}
                onPointerDown={(e) => {
                  if (tool !== 'select') return
                  e.cancelBubble = true
                  effort.click()
                  s.selectProposal(p.id)
                }}
              />
            )
          })}
          {visibleProposals.map((p) => (
            <Text
              key={`t-${p.id}`}
              x={p.box.x} y={p.box.y - fontSize * 1.3}
              text={`${p.label} ${(p.score * 100).toFixed(0)}%`}
              fontSize={fontSize} fill={PROPOSAL_COLOR} listening={false}
            />
          ))}

          {s.smartPreview && s.smartPreview.polygon.length >= 6 && (
            <Line points={s.smartPreview.polygon} closed stroke={SMART_COLOR} strokeWidth={2 * k}
                  fill={SMART_COLOR + '44'} listening={false} />
          )}
          {s.smartBox && (
            <Rect x={s.smartBox.x} y={s.smartBox.y} width={s.smartBox.w} height={s.smartBox.h}
                  stroke={SMART_COLOR} strokeWidth={1.5 * k} dash={[6 * k, 4 * k]} listening={false} />
          )}
          {s.smartPoints.map((p, i) => (
            <Circle key={`sp-${i}`} x={p.x} y={p.y} radius={5 * k} fill={p.label ? '#22c55e' : '#ef4444'}
                    stroke="#fff" strokeWidth={1.5 * k} listening={false} />
          ))}

          {drag && (
            <Rect x={Math.min(drag.x1, drag.x2)} y={Math.min(drag.y1, drag.y2)}
                  width={Math.abs(drag.x2 - drag.x1)} height={Math.abs(drag.y2 - drag.y1)}
                  stroke="#fff" strokeWidth={1.5 * k} dash={[6 * k, 4 * k]} listening={false} />
          )}

          {tool === 'polygon' && draftPolygon.length > 0 && (
            <>
              <Line points={cursor ? [...draftPolygon, cursor.x, cursor.y] : draftPolygon}
                    stroke="#fff" strokeWidth={1.5 * k} listening={false} />
              {Array.from({ length: draftPolygon.length / 2 }, (_, i) => (
                <Circle key={`d-${i}`} x={draftPolygon[i * 2]} y={draftPolygon[i * 2 + 1]}
                        radius={(i === 0 ? 6 : 4) * k} fill={i === 0 ? '#22c55e' : '#fff'} listening={false} />
              ))}
            </>
          )}
        </Layer>
      </Stage>

      <div data-tour="zoom" className="absolute bottom-3 right-3 flex gap-2 text-sm">
        <span className="rounded bg-neutral-950/80 px-2 py-1.5 text-coffee-300">{Math.round(view.scale * 100)}%</span>
        <button onClick={() => zoom(1 / 1.25)} aria-label="Zoom out"
                className="rounded bg-neutral-950/80 px-3 py-1.5 text-coffee-300 hover:bg-neutral-800">−</button>
        <button onClick={() => zoom(1.25)} aria-label="Zoom in"
                className="rounded bg-neutral-950/80 px-3 py-1.5 text-coffee-300 hover:bg-neutral-800">+</button>
        <button onClick={fit} className="rounded bg-neutral-950/80 px-2 py-1.5 text-coffee-300 hover:bg-neutral-800">
          Fit (F)
        </button>
      </div>
      {!img && (
        <div className="absolute inset-0 flex items-center justify-center text-neutral-400">Loading image…</div>
      )}
    </div>
  )
}
