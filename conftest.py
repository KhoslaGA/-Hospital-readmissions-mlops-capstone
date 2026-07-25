"""
conftest.py — makes the project root importable during test collection.

pytest's default 'prepend' import mode inserts the directory containing the
rootdir conftest.py into sys.path, so `import app` and `import config` resolve
when tests are invoked as `pytest tests/` (bare pytest does not add the CWD).
"""
