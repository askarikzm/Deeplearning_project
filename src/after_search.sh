#!/bin/sh
cd /root/fyp; . .venv/bin/activate
while [ ! -f logs/search_done.flag ]; do sleep 20; done
python -I src/select_and_test.py > logs/select_and_test.out 2>&1 && python -I src/make_notebooks.py >> logs/select_and_test.out 2>&1 && \
for p in p1 p2 p3; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/${p}_crispdm.ipynb >> logs/nbexec.out 2>&1; done
echo done > logs/after_done.flag
