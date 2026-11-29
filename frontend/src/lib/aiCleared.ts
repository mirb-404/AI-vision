/**
 * Images where the user removed the AI's labels. The always-on assistant does not label them
 * again on the next visit ("Look again" still works). Remembered in this browser only.
 */
const key = (projectId: number) => `annotator.aiCleared.${projectId}`

function load(projectId: number): Set<number> {
  try {
    return new Set(JSON.parse(localStorage.getItem(key(projectId)) ?? '[]') as number[])
  } catch {
    return new Set()
  }
}

/** Forget every "AI labels removed" and "already scanned" mark of a project (after a reset the
 * assistant labels again). */
export function clearAiCleared(projectId: number) {
  try {
    localStorage.removeItem(key(projectId))
    localStorage.removeItem(scannedKey(projectId))
  } catch {
    /* storage unavailable */
  }
}

export function isAiCleared(projectId: number, imageId: number): boolean {
  return load(projectId).has(imageId)
}

export function setAiCleared(projectId: number, imageId: number, cleared: boolean) {
  const ids = load(projectId)
  if (cleared) ids.add(imageId)
  else ids.delete(imageId)
  try {
    localStorage.setItem(key(projectId), JSON.stringify([...ids]))
  } catch {
    /* storage unavailable: the assistant just labels again next time */
  }
}

/**
 * Images the always-on assistant has already scanned. It scans an image once: opening it again
 * (after fixing marks or marking it done) does not add new suggestions; "Look again" still does.
 */
const scannedKey = (projectId: number) => `annotator.aiScanned.${projectId}`

export function isAiScanned(projectId: number, imageId: number): boolean {
  try {
    return (JSON.parse(localStorage.getItem(scannedKey(projectId)) ?? '[]') as number[]).includes(imageId)
  } catch {
    return false
  }
}

export function setAiScanned(projectId: number, imageId: number) {
  try {
    const ids = new Set(JSON.parse(localStorage.getItem(scannedKey(projectId)) ?? '[]') as number[])
    ids.add(imageId)
    localStorage.setItem(scannedKey(projectId), JSON.stringify([...ids]))
  } catch {
    /* storage unavailable: done images are still skipped (status check) */
  }
}
