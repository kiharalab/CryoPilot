// Preferences are local to this browser. Private windows and full storage
// should never prevent opening the app or switching projects.
export function read(key, fallback = null) {
  try {
    return localStorage.getItem(key) ?? fallback
  } catch {
    return fallback
  }
}

export function write(key, value) {
  try {
    if (value == null) localStorage.removeItem(key)
    else localStorage.setItem(key, value)
  } catch {
    // Persistence is optional.
  }
}

export function readJSON(key, fallback = null) {
  try {
    return JSON.parse(read(key)) ?? fallback
  } catch {
    return fallback
  }
}

export function writeJSON(key, value) {
  write(key, value == null ? null : JSON.stringify(value))
}
