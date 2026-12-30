"""Experiment 20 (GPU): newer vision-language models on the 6000 questions of the large COCO study.
Run on the VM:  python3 colab_exp20_newer_models.py ov25|qwen35|qwen38 coco_large_questions.json OUT.jsonl [N]

Plan fixed before any output of these models was seen:
  * models: LLaVA-OneVision-2.5-9B-Instruct, Qwen3.5-9B and Qwen3.8-27B (revisions below), all in 4-bit NF4 with the vision
    tower and output head unquantised, thinking disabled; LLaVA-1.5-7B and Qwen2-VL-2B stay in the paper;
  * same questions, development/evaluation images, OWLv2 scores, gate rule, calibrator, splits and bootstrap as
    revision/make_coco_large.py; prompt and yes/no read-out as for Qwen2-VL in colab_exp18_coco_large.py;
  * alpha in {0.05, 0.10}, both reported for every model that finishes, whatever the outcome (0.05 is added because newer
    models may err on fewer than 10% of the questions; for LLaVA-1.5 and Qwen2-VL it is an exploratory level).
The only check on early rows is technical (no NaN, probability mass on yes/no, accuracy above chance).
"p" is P(yes) among yes/no; "mass" is the total next-token probability of the yes/no tokens. Restarts after the last line.
Status: ov25 and qwen38 were run on all 6000 questions; qwen35, meant as a smaller stand-in for qwen38, was not run.
SPLIT=1 keeps the token embedding and the output head (both unquantised) in CPU memory so that Qwen3.8-27B may fit a 16 GB GPU."""
import io, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
MODELS = dict(ov25=("lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct", "926f79ebe96ec70f33524771d3d60d50e49c8c42"),
              qwen35=("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
              qwen38=("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"))
which, qf, out = sys.argv[1:4]; rows = json.load(open(qf))["rows"][:int(sys.argv[4]) if len(sys.argv) > 4 else None]; t0 = time.time()
start = sum(1 for _ in open(out)) if os.path.exists(out) else 0; M, rev = MODELS[which]
art = lambda o: ("an " if o[0] in "aeiou" else "a ") + o
def fetch(r):
    for k in range(6):
        try:
            b = urllib.request.urlopen(f"http://images.cocodataset.org/val2014/COCO_val2014_{r[0]:012d}.jpg", timeout=30).read()
            return Image.open(io.BytesIO(b)).convert("RGB")
        except Exception as e: err = e; time.sleep(2 ** k)
    raise err
kw = dict(revision=rev, trust_remote_code=which == "ov25")
proc = AutoProcessor.from_pretrained(M, **kw)
SPLIT = {f"model.{k}": 0 for k in ("visual", "language_model.layers", "language_model.norm", "language_model.rotary_emb")} | {"model.language_model.embed_tokens": "cpu", "lm_head": "cpu"}
vlm = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, device_map=SPLIT if os.environ.get("SPLIT") else {"": 0}, attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["lm_head", "visual"], llm_int8_enable_fp32_cpu_offload=bool(os.environ.get("SPLIT"))), **kw).eval()
def ids_for(ws):
    s = {tuple(proc.tokenizer(v, add_special_tokens=False).input_ids) for w in ws for v in (w, " " + w)}
    return [t[0] for t in s if len(t) == 1]
YES, NO = ids_for(["yes", "Yes", "YES"]), ids_for(["no", "No", "NO"])
print("ready", round(time.time() - t0), "GB", round(torch.cuda.memory_allocated() / 1e9, 1), "ids", YES, NO, flush=True)
f = open(out, "a"); pool = ThreadPoolExecutor(16); W = 32
for lo in range(start, len(rows), W):
    for r, img in zip(rows[lo:lo + W], pool.map(fetch, rows[lo:lo + W])):
        q = f"Is there {art(r[1])} in the image? Answer yes or no."
        text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], tokenize=False,
                                        add_generation_prompt=True, **({} if which == "ov25" else dict(enable_thinking=False)))
        inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        with torch.inference_mode(): lg = vlm(**inp, logits_to_keep=1).logits[0, -1].float()
        y, n = lg[YES].logsumexp(0), lg[NO].logsumexp(0)
        if lo == start and r is rows[lo]: print(repr(text), "| top:", [proc.tokenizer.decode([i]) for i in lg.topk(5).indices.tolist()], flush=True)
        f.write(json.dumps(dict(img=r[0], obj=r[1], gold=r[2], p=round(torch.sigmoid(y - n).item(), 6), mass=round((torch.logaddexp(y, n) - lg.logsumexp(0)).exp().item(), 5))) + "\n")
    f.flush(); print(lo + W, round(time.time() - t0), flush=True)
print("DONE", flush=True)
