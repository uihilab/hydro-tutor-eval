// Lets a lesson drive an activity from outside (animation presets, narration cues).
// The page posts { type: "hydrotutor:preset", preset } into the activity's iframe; a preset
// only sets the activity's own sliders and presses its own buttons, exactly as a learner
// would, so no activity code changes. Preset shape:
//   { set: { sliderId: value }, click: [buttonId], press: [buttonId held down], reset: true }
// Everything runs synchronously: slider "input" handlers finish before the buttons are
// pressed, and timers can be throttled inside sandboxed cross-origin frames.
//
// It also reports the activity's full height ({ type: "hydrotutor:size", height }) whenever it
// changes, so the lesson page can size the frame to show the whole activity without scrolling.
// The frame is cross-origin (sandboxed), so the page cannot measure it itself.
// Presets may also arrive through a host's wrapper frame; the page posts them to nested frames too.
;(() => {
  const widget = document.querySelector(".widget-container") || document.body.firstElementChild || document.body
  const pad = parseFloat(getComputedStyle(document.body).paddingTop) + parseFloat(getComputedStyle(document.body).paddingBottom)
  let last = 0
  const report = () => {
    const height = Math.ceil(widget.getBoundingClientRect().height + pad)
    if (Math.abs(height - last) < 2) return
    last = height
    // to every frame above, not only the parent: a host may wrap this page in a frame of its own
    for (let w = window; w !== w.parent; ) {
      w = w.parent
      w.postMessage({ type: "hydrotutor:size", height }, "*")
    }
  }
  new ResizeObserver(report).observe(widget)
  window.addEventListener("load", report)
  report()
})()
window.addEventListener("message", (event) => {
  const message = event.data
  if (!message || message.type !== "hydrotutor:preset" || !message.preset) return
  const preset = message.preset
  const byId = (id) => document.getElementById(id)

  if (preset.reset !== false) byId("resetBtn")?.click()

  for (const [id, value] of Object.entries(preset.set ?? {})) {
    const el = byId(id)
    if (!el) continue
    el.value = value
    el.dispatchEvent(new Event("input", { bubbles: true }))
    el.dispatchEvent(new Event("change", { bubbles: true }))
  }
  for (const id of preset.click ?? []) byId(id)?.click()
  for (const id of preset.press ?? []) {
    const el = byId(id)
    el?.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }))
    el?.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }))
  }
})
