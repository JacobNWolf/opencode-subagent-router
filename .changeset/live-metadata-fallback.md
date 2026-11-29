---
'@jacobwolf/opencode-subagent-router': patch
---

Retry ladder resolution with live Models.dev metadata when OpenCode's cached `models.json` cannot resolve the parent model, so newly released parents (such as Fable 5.2) route to cheaper same-generation models instead of only their own low-effort variant.
