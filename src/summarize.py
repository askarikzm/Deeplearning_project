import json
S=json.load(open("/root/fyp/configs/selected_models.json"))
print("key scale val testF1 ci_lo ci_hi acc novF1 novAcc paramsM time vram")
for k,n in S.items():
    t=json.load(open(f"/root/fyp/results/{n}.json"))["test_res"]
    print(k,t["scale"],round(t["val_macroF1"],3),round(t["test_macroF1"],3),round(t["test_macroF1_ci95"][0],3),round(t["test_macroF1_ci95"][1],3),round(t["test_acc"],3),round(t["test_novel_api_macroF1"],3),round(t["test_novel_api_acc"],3),round(t["trainable_params"]/1e6,2),round(t["train_time_s"]),round(t["peak_vram_GB"],2))
