"""lipspot: Phase 4 baselines, word spotting and ablations (plans/PHASE4_PLAN.md).

The package must stay light to import: DataLoader workers are spawned (Windows), and
each one re-imports it. It never imports scripts/phase2/*, scripts/phase3/common.py,
whisper, dlib or scenedetect; tests/test_no_heavy_imports.py checks that.
"""
