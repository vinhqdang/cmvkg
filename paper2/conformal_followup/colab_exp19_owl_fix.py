"""Experiment 19 (GPU): recompute OWLv2 scores of POPE adversarial rows 0..2999 whose question says "Is there an ...".
colab_exp3/5/16 stripped "is there a" first and queried "a photo of a n umbrella". Here the query names the object with the
right article. A sample of the unaffected rows is recomputed with the original query string as a reproducibility check.
Run on the VM: python3 colab_exp19_owl_fix.py OUT.json"""
import json, sys, torch
from datasets import load_dataset
from transformers import Owlv2ForObjectDetection, Owlv2Processor
O = "google/owlv2-base-patch16-ensemble"; op = Owlv2Processor.from_pretrained(O); od = Owlv2ForObjectDetection.from_pretrained(O).to("cuda").eval()
def old(q):
    q = q.lower()
    for k in ["is there a", "is there an", "in the image?", "in the picture?", "?"]: q = q.replace(k, "")
    return "a photo of a " + q.strip()
def score(img, t):
    with torch.no_grad(): return round(od(**op(text=[[t]], images=img, return_tensors="pt").to("cuda")).logits.sigmoid().max().item(), 5)
out = []
for i, r in enumerate(load_dataset("lmms-lab/POPE", split="test", streaming=True)):
    if i >= 3000: break
    q = r["question"]; an = q.lower().startswith("is there an ")
    if not an and i % 60: continue
    img = r["image"].convert("RGB"); rec = dict(row=i, question=q, an=an, old=score(img, old(q)))
    if an: rec["new"] = score(img, "a photo of an " + q.lower().replace("is there an ", "").split(" in the ")[0].strip())
    out.append(rec)
json.dump(out, open(sys.argv[1], "w")); print("DONE", len(out))
