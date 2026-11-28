---
'@jacobwolf/opencode-subagent-router': minor
---

Fixes subagent ladder resolution by reading OpenCode's local `models.json` cache (with event-driven invalidation and an 8s live-fetch timeout), excluding `-fast`/`-flex`/`-ultrafast` service-tier siblings, preventing newer expensive models from superseding cheaper same-family models, and appending `parent#low` as the top downgrade rung with semantic rung tiers.
