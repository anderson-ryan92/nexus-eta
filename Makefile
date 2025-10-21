PY=python3
export $(shell sed -n 's/^\([^#][^=]*\)=.*/\1/p' .env 2>/dev/null)

setup:
\t$(PY) -m pip install --user -r requirements.txt

emit:
\t$(PY) bin/emitter_loop.py

watchdog:
\t$(PY) bin/freshness_watch.py
