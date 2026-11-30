---
'@jacobwolf/opencode-subagent-router': minor
---

Classify interrupted subagent runs by OpenCode's interrupt reason so a user changing their mind no longer counts as a model failure. Only `inactivity` interrupts, and user interrupts followed by a similar re-asked task, now count toward vector escalation. Shutdown and superseded runs record `cancelled`, other user interrupts record `abandoned`, and existing unretried `interrupted` history is reclassified as `abandoned`.
