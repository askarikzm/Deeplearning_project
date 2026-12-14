#!/bin/sh
# val-only lr-scale search: 3 pipelines x 4 models x 3 scales. Test is NOT evaluated here.
cd /root/fyp; . .venv/bin/activate
for P in "p1 resnet18 distilbert" "p2 efficientnet_b0 minilm" "p3 mobilenet_v3_large tinybert"; do
 set -- $P
 for M in img api concat fusion; do
  for S in 0.3 1 3; do
   if [ $M = img ]; then E=100; B=32; else E=80; B=16; fi
   python -I src/train.py --mode $M --cnn $2 --txt $3 --scale $S --epochs $E --bs $B --patience 12 --name ${1}_${M}_s${S} > /dev/null 2>&1
  done
 done
done
echo done > logs/search_done.flag
