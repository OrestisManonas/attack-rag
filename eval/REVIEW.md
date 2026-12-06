# Label review

All 50 gold labels in `questions.jsonl` were drafted by the assistant and then reviewed
one by one by the project owner (2026-12-06) in a review sheet. Each row showed the question,
the proposed technique, and the technique's own ATT&CK definition and link.

Outcome:
- 44 labels accepted as drafted. A few were first marked "unsure" and accepted after the
  technique definitions were explained (q04, q16, q19, q43, q46-q50).
- 1 label corrected: **q26** ("copy tools to other hosts through C$ or ADMIN$ shares")
  was labeled only T1021.002 (SMB/Windows Admin Shares). The reviewer pointed out that
  the question is about *copying tools*, so **T1570 Lateral Tool Transfer** was added
  (the question is now multi-technique).

Rules used for the labels:
- Gold IDs must exist (live, not revoked) in ATT&CK v20.1. Several IDs common in older
  material were revoked in v19/v20, e.g. T1562.001 -> T1685 and T1070.001 -> T1685.005.
- Out-of-scope questions have no gold ID: the expected behavior is "not covered".
- The split (dev 20 / test 30) is stratified by question type with seed 42 and was fixed
  before any retrieval result was seen.
