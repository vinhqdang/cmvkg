"""Experiment 18 (GPU): signals for the large one-question-per-image COCO study (questions: revision/make_coco_large.py).
Run on the VM:  python3 colab_exp18_coco_large.py llava|qwen coco_large_questions.json OUT.jsonl
Same models, prompts and yes/no read-out as colab_exp16_pope_ext.py (LLaVA-1.5-7B, 4-bit) and colab_exp8_backbone.py
(Qwen2-VL-2B). OWLv2 runs with LLaVA only, since its score does not depend on the VLM; the query names the annotated
category. One JSON line per question; a restart continues after the last finished line."""
import io, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
from transformers import (AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration, Owlv2ForObjectDetection,
                          Owlv2Processor, Qwen2VLForConditionalGeneration)
which, qf, out = sys.argv[1:4]; rows = json.load(open(qf))["rows"]; dev = "cuda"; t0 = time.time()
done = [json.loads(l) for l in open(out)] if os.path.exists(out) else []; start = len(done)
art = lambda o: ("an " if o[0] in "aeiou" else "a ") + o
def fetch(r):
    for k in range(6):
        try:
            b = urllib.request.urlopen(f"http://images.cocodataset.org/val2014/COCO_val2014_{r[0]:012d}.jpg", timeout=30).read()
            return Image.open(io.BytesIO(b)).convert("RGB")
        except Exception as e: err = e; time.sleep(2 ** k)
    raise err
if which == "llava":
    M = "llava-hf/llava-1.5-7b-hf"; proc = AutoProcessor.from_pretrained(M)
    vlm = LlavaForConditionalGeneration.from_pretrained(M, quantization_config=BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16), torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto").eval()
    O = "google/owlv2-base-patch16-ensemble"; op = Owlv2Processor.from_pretrained(O); od = Owlv2ForObjectDetection.from_pretrained(O).to(dev).eval()
else:
    M = "Qwen/Qwen2-VL-2B-Instruct"; proc = AutoProcessor.from_pretrained(M)
    vlm = Qwen2VLForConditionalGeneration.from_pretrained(M, torch_dtype=torch.float16, device_map="auto").eval()
def ids_for(ws):
    s = {tuple(proc.tokenizer(v, add_special_tokens=False).input_ids) for w in ws for v in (w, " " + w)}
    return [t[0] for t in s if len(t) == 1]
YES, NO = ids_for(["yes", "Yes", "YES"]), ids_for(["no", "No", "NO"]); print("ready", time.time() - t0, flush=True)
f = open(out, "a"); pool = ThreadPoolExecutor(16); W = 64
for lo in range(start, len(rows), W):
    for r, img in zip(rows[lo:lo + W], pool.map(fetch, rows[lo:lo + W])):
        q = f"Is there {art(r[1])} in the image?"
        if which == "llava": text = f"USER: <image>\n{q}\nAnswer the question using a single word yes or no. ASSISTANT:"
        else: text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + " Answer yes or no."}]}],
                                              tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt").to(dev); rec = dict(img=r[0], obj=r[1], gold=r[2])
        inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
        with torch.no_grad():
            lg = vlm(**inp).logits[0, -1].float(); rec["p"] = round(torch.sigmoid(lg[YES].logsumexp(0) - lg[NO].logsumexp(0)).item(), 6)
            if which == "llava":
                oi = op(text=[[f"a photo of {art(r[1])}"]], images=img, return_tensors="pt").to(dev)
                rec["owl"] = round(od(**oi).logits.sigmoid().max().item(), 5)
        f.write(json.dumps(rec) + "\n")
    f.flush(); print(lo + W, round(time.time() - t0), flush=True)
print("DONE", flush=True)
