import argparse
import time
import json
from PIL import Image
from io import BytesIO
import requests
from cmvkg_guard.pipeline import CMVKGGuard
from cmvkg_guard.config import CMVKGConfig

def run_experiment(args):
    print("--- Starting Enhanced Experiment ---")
    
    config = CMVKGConfig()
    config.vlm_model_path = args.model
    if args.disable_external_kg:
        print("[Ablation] External Knowledge Disabled")
        config.use_external_kg = False
         
    # Initialize Guard
    start_time = time.time()
    guard = CMVKGGuard(config=config)
    print(f"Initialization took: {time.time() - start_time:.2f}s")
    
    samples = [
        {"id": 1, "image_url": "http://images.cocodataset.org/val2017/000000039769.jpg", "query": "What are the cats doing?", "description": "Standard cat"}
    ]
    
    results = []
    for sample in samples:
        print(f"\nProcessing Sample {sample['id']}: {sample['query']}")
        try:
            response = requests.get(sample['image_url'], timeout=10)
            image = Image.open(BytesIO(response.content))
            
            t0 = time.time()
            output = guard.generate(image, sample['query'], max_tokens=10)
            inference_time = time.time() - t0
            
            result_entry = {
                "sample_id": sample['id'],
                "query": sample['query'],
                "generated_text": output["generated_text"],
                "corrections": output["corrections"],
                "inference_time": inference_time,
                "graph_stats": output["graph_stats"]
            }
            results.append(result_entry)
            print(f"Generated: {output['generated_text']}")
        except Exception as e:
            print(f"Error: {e}")
            
    with open("experimental_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Done")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf", help="LLaVA-1.5 checkpoint")
    parser.add_argument("--disable_external_kg", action="store_true")
    args = parser.parse_args()
    run_experiment(args)
