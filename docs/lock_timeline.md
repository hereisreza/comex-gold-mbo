# Lock timeline

1. Rule, thresholds, execution replay and account rules built on data up to 22 Sep 2026, then frozen.
2. First version of the twelve sizing networks trained (fit: Jul 2024 to Jun 2025; epochs chosen on validation) and frozen.
3. Forward sample (23 Sep to 27 Nov 2026, 57 files) prepared in an isolated folder. Test plan written on 1 Dec 2026: three arms, two cost assumptions, 24 paths, block-bootstrap statistics. Feature parity checked on 2,063 overlap candidates before scoring. A first forward replay was discarded before scoring because it loaded the wrong archived price file.
4. Only afterwards were 20 pairwise vote networks and two logistic benchmarks trained and replayed on all periods, including the forward window. The one-unit GRU was chosen after that comparison, so the vote comparison is a selection exercise, reported with data-snooping corrections.
