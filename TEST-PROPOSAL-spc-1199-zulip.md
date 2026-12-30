TEST PROPOSAL
Bead: spc-1199
Test: TestZulipEnginePosts.test_fr26_fr27_forms_land_in_stream_and_topic (packages/spctr/tests/test_schedules_zulip.py:447)
Spec clause: FR 53 — "the failure notice is a template with {id} {label} {error} {store}; default form plus the resolved store directory." The test pins the OLD format "⚠️ Schedule {id} ({label}) failed: {error}" without the " (store: {store})" suffix.
Input the code received: The new default format produces "⚠️ Schedule agent-fail (agent-fail) failed: agent dispatch returned status 'failed' (store: /tmp/.../schedules)".
Change: Update all expected post strings in the `posts == [...]` assertion to include the " (store: {store_dir})" suffix. The store_dir is `tmp_path / "schedules"`.
Proposal range: <to be filled by orchestrator>

---

TEST PROPOSAL
Bead: spc-1199
Test: TestTwoEnginesOneDirectory.test_due_claim_catch_up_and_recovery_are_platform_scoped (packages/spctr/tests/test_schedules_zulip.py:544)
Spec clause: FR 53 — same as above. The test pins the old failure notice format without the store suffix.
Input the code received: The new default format produces "⚠️ Schedule z-poll (z-poll) failed: z-poll (store: /tmp/.../schedules)".
Change: Update the expected string to `("55", "⚠️ Schedule z-poll (z-poll) failed: z-poll (store: {store_dir})")` where store_dir is the test's schedule directory.
Proposal range: <to be filled by orchestrator>
