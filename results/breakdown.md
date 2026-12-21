# Next-Step Bench — results breakdown (generated from runs/eval/*/summary.json by scripts/06_report.py)

## Overall

| model | attempts | moments pass | tasks mean | tasks full pass | combined across tries [min–max] | across-try range | within-item mean range (moments / tasks) |
|---|---|---|---|---|---|---|---|---|
| GLM 5.3 Flash (untrained) | 195 | 0.9133 | 0.8711 | 0.6222 | 0.9036 [0.8923–0.9138] | 0.0215 | 0.020 / 0.173 |
| GLM 5.3 Flash + already-checked hint | 195 | 0.9000 | 0.8978 | 0.6667 | 0.8995 [0.8800–0.9200] | 0.0400 | 0.040 / 0.067 |
| GLM 5.3 (teacher, ceiling) | 195 | 0.9067 | 0.8978 | 0.6444 | 0.9046 [0.8862–0.9138] | 0.0276 | 0.040 / 0.067 |
| Kimi K3.1 Pro (ceiling) | 195 | 0.8600 | 0.7822 | 0.2444 | 0.8421 [0.8154–0.8708] | 0.0554 | 0.080 / 0.133 |

## Moments by kind

| model | right_place | next_place | take_fact | stop | no_tool |
|---|---|---|---|---|---|
| GLM 5.3 Flash (untrained) | 1.0000 | 0.9667 | 1.0000 | 0.6000 | 1.0000 |
| GLM 5.3 Flash + already-checked hint | 1.0000 | 0.9333 | 1.0000 | 0.5667 | 1.0000 |
| GLM 5.3 (teacher, ceiling) | 1.0000 | 1.0000 | 0.9333 | 0.6000 | 1.0000 |
| Kimi K3.1 Pro (ceiling) | 1.0000 | 0.9333 | 1.0000 | 0.3667 | 1.0000 |

## Task checks

| model | outcome | coverage | order | efficiency | stopping |
|---|---|---|---|---|---|
| GLM 5.3 Flash (untrained) | 0.9556 | 0.8000 | 0.8444 | 0.8222 | 0.9333 |
| GLM 5.3 Flash + already-checked hint | 1.0000 | 0.8222 | 0.8444 | 0.8444 | 0.9778 |
| GLM 5.3 (teacher, ceiling) | 0.9333 | 0.8444 | 0.8667 | 0.8444 | 1.0000 |
| Kimi K3.1 Pro (ceiling) | 1.0000 | 0.8889 | 0.8889 | 0.4000 | 0.7333 |

## Task score by template

| template | model | mean score | attempts |
|---|---|---|---|
| conference_vs_offsite | GLM 5.3 (teacher, ceiling) | 1.0000 | 6 |
| conference_vs_offsite | GLM 5.3 Flash (untrained) | 1.0000 | 6 |
| conference_vs_offsite | GLM 5.3 Flash + already-checked hint | 1.0000 | 6 |
| conference_vs_offsite | Kimi K3.1 Pro (ceiling) | 0.8333 | 6 |
| inbox_to_ticket | GLM 5.3 (teacher, ceiling) | 0.6000 | 6 |
| inbox_to_ticket | GLM 5.3 Flash (untrained) | 0.7333 | 6 |
| inbox_to_ticket | GLM 5.3 Flash + already-checked hint | 0.6000 | 6 |
| inbox_to_ticket | Kimi K3.1 Pro (ceiling) | 0.6667 | 6 |
| late_order_event | GLM 5.3 (teacher, ceiling) | 0.8000 | 6 |
| late_order_event | GLM 5.3 Flash (untrained) | 0.8000 | 6 |
| late_order_event | GLM 5.3 Flash + already-checked hint | 0.8333 | 6 |
| late_order_event | Kimi K3.1 Pro (ceiling) | 0.6000 | 6 |
| oncall_handoff | GLM 5.3 (teacher, ceiling) | 0.8667 | 3 |
| oncall_handoff | GLM 5.3 Flash (untrained) | 0.6000 | 3 |
| oncall_handoff | GLM 5.3 Flash + already-checked hint | 1.0000 | 3 |
| oncall_handoff | Kimi K3.1 Pro (ceiling) | 0.8667 | 3 |
| order_status_email | GLM 5.3 (teacher, ceiling) | 1.0000 | 3 |
| order_status_email | GLM 5.3 Flash (untrained) | 1.0000 | 3 |
| order_status_email | GLM 5.3 Flash + already-checked hint | 1.0000 | 3 |
| order_status_email | Kimi K3.1 Pro (ceiling) | 0.9333 | 3 |
| outage_tickets_oncall | GLM 5.3 (teacher, ceiling) | 1.0000 | 6 |
| outage_tickets_oncall | GLM 5.3 Flash (untrained) | 0.9333 | 6 |
| outage_tickets_oncall | GLM 5.3 Flash + already-checked hint | 1.0000 | 6 |
| outage_tickets_oncall | Kimi K3.1 Pro (ceiling) | 0.7667 | 6 |
| policy_quote | GLM 5.3 (teacher, ceiling) | 1.0000 | 3 |
| policy_quote | GLM 5.3 Flash (untrained) | 1.0000 | 3 |
| policy_quote | GLM 5.3 Flash + already-checked hint | 1.0000 | 3 |
| policy_quote | Kimi K3.1 Pro (ceiling) | 0.7333 | 3 |
| refund_followup | GLM 5.3 (teacher, ceiling) | 1.0000 | 3 |
| refund_followup | GLM 5.3 Flash (untrained) | 0.9333 | 3 |
| refund_followup | GLM 5.3 Flash + already-checked hint | 1.0000 | 3 |
| refund_followup | Kimi K3.1 Pro (ceiling) | 0.8667 | 3 |
| renewal_reminder | GLM 5.3 (teacher, ceiling) | 0.9333 | 6 |
| renewal_reminder | GLM 5.3 Flash (untrained) | 0.9333 | 6 |
| renewal_reminder | GLM 5.3 Flash + already-checked hint | 0.9000 | 6 |
| renewal_reminder | Kimi K3.1 Pro (ceiling) | 0.8000 | 6 |
| ticket_triage | GLM 5.3 (teacher, ceiling) | 0.9333 | 3 |
| ticket_triage | GLM 5.3 Flash (untrained) | 0.7333 | 3 |
| ticket_triage | GLM 5.3 Flash + already-checked hint | 0.8000 | 3 |
| ticket_triage | Kimi K3.1 Pro (ceiling) | 1.0000 | 3 |

## Usage (list price, from usage.jsonl)

| run | model | calls | prompt tokens | cached | completion | list price |
|---|---|---|---|---|---|---|
| untrained_flash | accounts/fireworks/models/glm-5p3-flash | 334 | 579,365 | 491,364 | 18,162 | $0.0370 |
| untrained_flash_hint | accounts/fireworks/models/glm-5p3-flash | 326 | 599,227 | 513,408 | 17,471 | $0.0370 |
| ceiling_glm53 | accounts/fireworks/models/glm-5p3 | 329 | 571,066 | 541,958 | 18,781 | $0.2643 |
| ceiling_kimi | accounts/fireworks/models/kimi-k3p1-pro | 340 | 616,236 | 267,206 | 51,100 | $1.2625 |

