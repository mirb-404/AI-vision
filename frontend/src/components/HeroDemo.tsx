/**
 * Looping homepage demo (pure SVG + CSS, no image files): a person in a simple scene, the AI scans
 * the picture, draws a box, names it, traces the exact outline, and the user confirms with "Yes".
 * One 7 s cycle; with reduced motion the finished state is shown still.
 */
export function HeroDemo() {
  return (
    <div className="hero-demo glass relative aspect-[4/3] w-full max-w-md overflow-hidden rounded-2xl border border-ink-300 shadow-[0_18px_40px_-18px_rgb(9_9_11/0.45)]"
         role="img" aria-label="Animation: the AI finds a person in a photo, outlines it and asks to confirm">
      <svg viewBox="0 0 400 300" className="absolute inset-0 h-full w-full">
        <defs>
          <linearGradient id="hd-sky" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#d4d4d8" />
            <stop offset="1" stopColor="#f4f4f5" />
          </linearGradient>
          <linearGradient id="hd-scan" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0" stopColor="#ffffff" stopOpacity="0" />
            <stop offset="0.5" stopColor="#ffffff" stopOpacity="0.85" />
            <stop offset="1" stopColor="#ffffff" stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* The "photo": sky, hills, ground, sun, a tree. */}
        <rect width="400" height="300" fill="url(#hd-sky)" />
        <circle cx="320" cy="62" r="22" fill="#e4e4e7" />
        <path d="M0 205 Q90 160 180 196 T400 186 V300 H0 Z" fill="#a1a1aa" />
        <path d="M0 232 Q120 210 230 230 T400 226 V300 H0 Z" fill="#71717a" />
        <rect x="58" y="150" width="8" height="60" rx="3" fill="#3f3f46" />
        <circle cx="62" cy="140" r="26" fill="#52525b" />

        {/* The person. */}
        <g fill="#18181b">
          <circle cx="212" cy="108" r="17" />
          <path d="M190 132 Q212 124 234 132 L240 196 L226 198 L224 252 L214 252 L212 206 L210 252 L200 252 L198 198 L184 196 Z" />
          <path d="M190 134 L172 178 L180 182 L196 146 Z" />
          <path d="M234 134 L252 178 L244 182 L228 146 Z" />
        </g>

        {/* 1. Scan line sweeping over the picture. */}
        <rect className="hd-scan" x="-120" y="0" width="120" height="300" fill="url(#hd-scan)" />

        {/* 2. Box drawn around the person. */}
        <rect className="hd-box" x="166" y="84" width="92" height="174" rx="4" fill="none"
              stroke="#ffffff" strokeWidth="3" strokeDasharray="532" />
        {/* 3. Name tag. */}
        <g className="hd-tag">
          <rect x="166" y="60" width="98" height="22" rx="11" fill="#09090b" />
          <text x="215" y="75" textAnchor="middle" fontSize="12" fontWeight="600" fill="#fafafa"
                fontFamily="Archivo Variable, sans-serif">person · 96 %</text>
        </g>
        {/* 4. Exact outline traced along the person (Magic select / SAM). */}
        <path className="hd-outline"
              d="M212 89 C224 89 231 99 230 110 C229 118 225 123 230 128 L236 131 L254 177 L245 184 L236 160 L240 196 L227 199 L225 254 L212 254 L212 210 L209 254 L198 254 L197 199 L183 196 L188 160 L180 184 L170 178 L188 131 L195 128 C199 123 194 118 194 110 C193 99 200 89 212 89 Z"
              fill="rgb(255 255 255 / 0.28)" stroke="#ffffff" strokeWidth="2.5" strokeLinejoin="round"
              strokeDasharray="760" />
        {/* 5. The user's "Yes". */}
        <g className="hd-yes">
          <rect x="262" y="226" width="92" height="28" rx="14" fill="#ffffff" stroke="#09090b" strokeWidth="1.5" />
          <text x="308" y="245" textAnchor="middle" fontSize="13" fontWeight="600" fill="#047857"
                fontFamily="Archivo Variable, sans-serif">✓ Yes</text>
        </g>
      </svg>
      <div className="hd-caption absolute bottom-2 left-3 rounded-full bg-ink-950/80 px-2.5 py-1 text-xs font-medium text-ink-50">
        ✦ AI marks it · you check it
      </div>
    </div>
  )
}
