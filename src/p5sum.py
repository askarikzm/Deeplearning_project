import json
d=json.load(open("/root/fyp/results/phase5_all.json"))
print("key | F1 full / half / none | acc none | lat_bs1 ms (p95) | thr bs32 /s | inf VRAM GB | train VRAM GB | params M (total/trainable)")
for k,r in d.items():
    print(k,"|",round(r["full"]["macroF1"],3),round(r["half_imports"]["macroF1"],3),round(r["no_imports"]["macroF1"],3),"|",round(r["no_imports"]["acc"],3),"|",round(r["latency_bs1_ms_median"],1),f"({r[chr(108)+chr(97)+chr(116)+chr(101)+chr(110)+chr(99)+chr(121)+chr(95)+chr(98)+chr(115)+chr(49)+chr(95)+chr(109)+chr(115)+chr(95)+chr(112)+chr(57)+chr(53)]:.1f})","|",round(r["throughput_bs32_samples_per_s"]),"|",round(r["inference_peak_VRAM_GB"],2),"|",round(r["train_peak_VRAM_GB"],2),"|",round(r["params_total_M"],1),round(r["trainable_params_M"],2))
