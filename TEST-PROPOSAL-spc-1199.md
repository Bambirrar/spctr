TEST PROPOSAL
Bead: spc-1199
Test: TestAC4NoticeText.test_r3_yaml_override_changes_posted_text (packages/spctr/tests/test_schedules_engine_files.py:958)
Spec clause: FR 53 — "the failure notice is a template with {id} {label} {error} {store}; default form plus the resolved store directory." The test overrides the format to "FAIL {id}{label} :: {error} @ {store}" (no ⚠️ prefix), then calls _failure_notices(h) which filters by c.startswith("⚠️"). The custom text can never match the filter. The test also asserts "⚠️" not in text, confirming the author knew the text lacks the prefix but still used the ⚠️-filtering helper.
Input the code received: The custom format renders to "FAIL ovr (My Label) :: boom @ /tmp/.../schedules" — correctly posted to h.sent, but invisible to _failure_notices.
Change: Replace `notices = _failure_notices(h)` with direct inspection of h.sent: `assert len(h.sent) == 1` and `assert h.sent[0][1].startswith("FAIL ovr (My Label) :: ")`.
Proposal range: <to be filled by orchestrator>

---

TEST PROPOSAL
Bead: spc-1199
Test: TestAC5Policy.test_r3_unknown_value_invalid_file (packages/spctr/tests/test_schedules_engine_files.py:1095)
Spec clause: FR 40 — invalid files are skipped, logged at ERROR once per content hash, and posted an invalid-file notice. The test expects _failure_notices(h) == [] but the invalid-file notice ("⚠️ Schedule file maybe.md is invalid...") also starts with ⚠️ and is correctly counted by _failure_notices.
Input the code received: The invalid-file notice is posted to fallback channel 99 with text starting "⚠️ Schedule file maybe.md is invalid and will not run: unknown on_failure 'maybe'".
Change: The invalid-file notice check already exists (`invalid_notices = [c for _d, c in h.sent if "maybe.md" in c]`). The failure-notice check should exclude invalid-file notices: `assert [c for c in _failure_notices(h) if "maybe.md" not in c] == []`.
Proposal range: <to be filled by orchestrator>

---

TEST PROPOSAL
Bead: spc-1199
Test: TestAC6Cooldown.test_zero_cooldown_posts_every_time (packages/spctr/tests/test_schedules_engine_files.py:1194)
Spec clause: AC2-r4 — "failure_notice_cooldown_seconds: 0 — every occurrence posts (no cooldown), still reason-change aware." With cron "* * * * *" and polls at NOW (12:00), NOW+30s (12:00:30), NOW+60s (12:01:00), only 2 distinct minute boundaries are crossed, so only 2 occurrences fire — not 3.
Input the code received: 3 poll calls but only 2 cron occurrences (12:00 and 12:01).
Change: Either add a 4th poll at NOW + timedelta(minutes=2) to produce a 3rd occurrence, or change the assertion to `assert len(notices) == 2` with a comment explaining that 3 polls span only 2 minute boundaries.
Proposal range: <to be filled by orchestrator>
