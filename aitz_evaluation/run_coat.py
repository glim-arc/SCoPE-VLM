import os
import json
import yaml
import time
import random
import glob
import re
import pandas as pd
from collections import defaultdict
from yacs.config import CfgNode as CN
from tqdm import tqdm
from coat.model import get_model
from coat.action_utils import extract_gt_action
from coat.agent import ScreenAgent
from coat.evaluate import ActionEvaluator 
import threading
import pprint 

class ScopeDataset(object):

    def __init__(self, json_path, image_base_dir, split="test"):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
        self.split = split
        
        self.data = self._load_data_()


    def _load_data_(self):
  
        try:
            with open(self.json_path, 'r', encoding='utf-8') as f:
                llava_data = json.load(f)
            
            converted_data = []
            for item in llava_data:
                step_data = self._convert_llava_to_aitz_format_(item)
                converted_data.append(step_data)
            
            return converted_data
            
        except Exception as e:
            return []

    def _convert_llava_to_aitz_format_(self, llava_item):

        episode_id, step_id = llava_item['id'].split('_')
        

        image_path = llava_item['image']
        if not os.path.isabs(image_path):
            image_full_path = os.path.join(self.image_base_dir, self.split, image_path)
        else:
            image_full_path = image_path
        

        human_prompt = llava_item['conversations'][0]['value']
        user_request = self._extract_user_request_(human_prompt)
        

        history_actions = self._extract_history_actions_(human_prompt)
        

        step_data = {
            'episode_id': episode_id,
            'step_id': int(step_id),
            'prev_step_id': int(step_id) - 1 if int(step_id) > 0 else None,
            'subset': 'custom', 
            'image_path': image_path,
            'image_full_path': image_full_path,
            'instruction': user_request,
            'history_actions': history_actions,
            'history_coat_actions': history_actions,  
            'next_image_full_path': None,  
            
 
            'ui_positions': [],
            'ui_text': [],
            'ui_types': [],
            'result_action': "",
            'coat_screen_desc': "",
            'coat_action_think': "",
            'coat_action_desc': "",
            'coat_action_result': "",
        }
        
        return step_data

    def _extract_user_request_(self, human_prompt):

        import re
        match = re.search(r'USER_REQUEST: ([^\n]+)', human_prompt)
        return match.group(1) if match else ""

    def _extract_history_actions_(self, human_prompt):

        import re
        match = re.search(r'HISTORY_ACTIONS: ([^\n]+)', human_prompt)
        if match:
            history_str = match.group(1)
            return [action.strip() for action in history_str.split(',')]
        return []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class AITZDataset(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = []
        
        custom_path = self.cfg.DATA.get("CUSTOM_JSON_PATH")
        
        if custom_path and os.path.exists(custom_path):
            print(f"Loading and transforming custom dataset from: {custom_path}")
            self.data = self._load_from_llava_json(custom_path)
        else:
            print(f"CUSTOM_JSON_PATH not found or invalid. Dataset will be empty.")
            
        print(f"Dataset successfully transformed. Total steps: {len(self.data)}")

    def _load_from_llava_json(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            llava_data_list = json.load(f)
        
        transformed_dataset = [self._transform_llava_step(step) for step in llava_data_list]
        return transformed_dataset

    def _transform_llava_step(self, llava_step):
        image_base_dir = self.cfg.DATA.get("IMAGE_BASE_DIR", "")
        relative_image_path = llava_step['image']
        
        full_image_path = os.path.join(image_base_dir, relative_image_path)
        
        transformed_step = {
            'id': llava_step['id'],
            'image_path': relative_image_path,
            'image_full_path': full_image_path, 
            'full_prompt': llava_step['conversations'][0]['value'],
            'ground_truth_response': llava_step['conversations'][1]['value'],
        }
        return transformed_step

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

# ==========================================================================================

def sinle_run_flow(agent:ScreenAgent, step_data:dict, save_dir:str):
    agent.flow(step_data, save_dir=save_dir)


def sinle_run_predict(agent:ScreenAgent, step_data:dict, save_dir:str):
    agent.predict(step_data, save_dir=save_dir)


def collect(cfg, num_threads=1, task="flow"):
    # cfg.MODEL.NAME = "openai"


    if task == "flow": todo_task = sinle_run_flow 
    if task == "predict": todo_task = sinle_run_predict
    
    if cfg.MODEL.NAME in ["gemini", "openai"]:
        print("using proxy ... ")
        os.environ['http_proxy'] = "your_proxy"
        os.environ['https_proxy'] = "your_proxy"
    

    
    dataset = AITZDataset(cfg)

    save_dir = os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME)
    agent = ScreenAgent(config=cfg)

    before_count = threading.active_count() + 1
    threads = []
    last_time = time.time()
    pbar = tqdm(dataset.data)
    for idx, step_data in enumerate(pbar):
        thread = threading.Thread(target=todo_task, args=(agent, step_data, save_dir))
        time.sleep(max(0.01-(time.time()-last_time), 0))
        thread.start()
        last_time = time.time()
        threads.append(thread)
        pbar.set_description(f"Active threads [{threading.active_count()-before_count}]")
        while threading.active_count() - before_count >= num_threads: time.sleep(1)

        if len(threads) == 100: 
            for thr in threads: thr.join()
            threads = []
    
    while threading.active_count() - before_count >0: time.sleep(1)
    for thr in threads: thr.join()

def collect_vllm(cfg, task="flow"):
    # cfg.MODEL.NAME = "openai"

    print(f"🔍 DEBUG: 모델명 = {cfg.MODEL.NAME}")
    print(f"🔍 DEBUG: 'scope' in 모델명 = {'scope' in cfg.MODEL.NAME.lower()}")
    print(f"🔍 DEBUG: CUSTOM_JSON_PATH 존재 = {hasattr(cfg.DATA, 'CUSTOM_JSON_PATH')}")

    if task == "flow": 
        todo_task = sinle_run_flow 
    if task == "predict": 
        todo_task = sinle_run_predict
    
    if cfg.MODEL.NAME in ["gemini", "openai"]:
        print("using proxy ... ")
        os.environ['http_proxy'] = "your_proxy"
        os.environ['https_proxy'] = "your_proxy"
    

    dataset = AITZDataset(cfg)


    save_dir = os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME)
    agent = ScreenAgent(config=cfg)


    pbar = tqdm(dataset.data)
    for idx, step_data in enumerate(pbar):
        pbar.set_description(f"Processing item {idx+1}/{len(dataset.data)}")

        todo_task(agent, step_data, save_dir)
    
    print("Processing complete!")



def extract_gt_action_from_response(response_str):
   
    if not isinstance(response_str, str):
        return None
    match = re.search(r'<action>(.*?)</action>', response_str, re.DOTALL)
    if match:
        try:
            action_json_str = match.group(1)
            return json.loads(action_json_str)
        except json.JSONDecodeError:
            return None
    return None

def evaluate(cfg, args):


    pred_files = glob.glob(os.path.join(args.pred_dir, '**', '*.json'), recursive=True)
    if not pred_files:
        return

    print(f"file length : {len(pred_files)}")

    demo_mode = cfg.get('DEMO_MODE', 'default_demo_mode')
    screen_mode = cfg.get('SCREEN_MODE', 'default_screen_mode')
    evaluator = ActionEvaluator(demo_mode=demo_mode, screen_mode=screen_mode)
    
    all_step_results = []
    
    for pred_file_path in tqdm(pred_files, desc="file processing"):
        try:
            with open(pred_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            continue


        pred_data = data 
        gt_action_dict = extract_gt_action_from_response(data.get('ground_truth_response', ''))
        
        try:
            episode_id, step_id = data['id'].split('_')
        except (KeyError, ValueError):
            episode_id, step_id = os.path.splitext(os.path.basename(pred_file_path))[0].split('_', 1)


        parent_dir = os.path.dirname(pred_file_path)
        subset_name = os.path.basename(os.path.dirname(parent_dir))
        gt_data = {
            'episode_id': episode_id,
            'step_id': int(step_id),
            'subset': subset_name,
            'gt_action': gt_action_dict,
            'image_full_path': 'dummy/path/to/image.png' 
        }

        step_result = evaluator(gt=gt_data, pred=pred_data)
        all_step_results.append(step_result)


    subset_results = defaultdict(list)
    for res in all_step_results:
        subset_results[res['subset']].append(res)
        
    print("\n\n" + "="*50)
    print("total results:")
    print("="*50)

    final_results = {}

    print("\n\n--- Total results ---")
    total_metrics = calculate_and_print_metrics(evaluator, all_step_results)
    final_results['total'] = total_metrics
    
    final_results['subsets'] = {}
    sorted_subsets = sorted(subset_results.keys())
    for subset_name in sorted_subsets:
        subset_steps = subset_results[subset_name]
        title = f"📁 {subset_name.upper()}"
        print(f"\n\n--- {title} results ---")
        subset_metrics = calculate_and_print_metrics(evaluator, subset_steps)
        final_results['subsets'][subset_name] = subset_metrics

    save_path = os.path.join(args.pred_dir, "evaluation_scores.json")
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)
    


def calculate_and_print_metrics(evaluator, step_results):
    if not step_results:
        return {}

    episode_groups = defaultdict(list)
    for step in step_results:
        episode_groups[step['episode_id']].append(step)
    for epid in episode_groups:
        episode_groups[epid].sort(key=lambda x: x['step_id'])
    
    episode_metrics = evaluator.compute_episode_metrics(episode_groups)
    print("\n[episode level metrics]")
    pprint.pprint(episode_metrics)

    atomic_metrics = evaluator.compute_atomic_metrics(step_results)
    print("\n[action level metrics]")
    pprint.pprint(atomic_metrics)
    
    return {"episode_metrics": episode_metrics, "atomic_metrics": atomic_metrics}

def print_metrics_report(evaluator, step_results, title):
    if not step_results:
        return

    print(f"\n\n--- {title} results ---")
    

    episode_groups = defaultdict(list)
    for step in step_results:
        episode_groups[step['episode_id']].append(step)
    
    for epid in episode_groups:
        episode_groups[epid].sort(key=lambda x: x['step_id'])

    episode_metrics = evaluator.compute_episode_metrics(episode_groups)
    pprint.pprint(episode_metrics)


    atomic_metrics = evaluator.compute_atomic_metrics(step_results)
    pprint.pprint(atomic_metrics)




def try_model(cfg):
    cfg.MODEL.NAME = "qwen2_vl_local"

    if cfg.MODEL.NAME in ["gemini", "openai"]:
        os.environ['http_proxy'] = "your_proxy"
        os.environ['https_proxy'] = "your_proxy"
    
    prompt = "Describe theimage."
    prompt_list = [("user", prompt)] 
    
    image_path = "android-in-the-wild/aitw_with_gpt/test/general/GENERAL-1359994677477286277/GENERAL-1359994677477286277_2.png"
    model = get_model(cfg, cfg.MODEL, seed=2024)

    res_json, res_state = model.get_response(image_path, prompt_list)
    print(res_json, res_state)
    pass

# ==========================================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CoAT Demo")
    parser.add_argument("--config-file", default="coat/config_aitz_test.yaml", metavar="FILE",  help="path to config file",)
    parser.add_argument("--task", default="eval", type=str, choices=['try', 'flow', 'predict', 'eval'])
    parser.add_argument("--num-threads", default=1, type=int, help="number of threads")
    parser.add_argument("--seed", default=2020, type=int, help="random seed")
    parser.add_argument("--use-vllm", action="store_true")
    # for eval task
    parser.add_argument("--pred-dir", type=str, help="directory with prediction files for evaluation")
    

    parser.add_argument("opts", help="Modify config options using the command-line",
                        default=None, nargs=argparse.REMAINDER, )
    args = parser.parse_args()

    print(args)
    
    random.seed(args.seed)

    cfg = CN(yaml.safe_load(open(args.config_file)))     
    cfg.merge_from_list(args.opts)
    cfg.use_vllm = args.use_vllm


    if args.task == "try": 
        try_model(cfg)
    if args.task in ['flow', 'predict']:
        if args.use_vllm:
            collect_vllm(cfg, task=args.task)
        else:
            collect(cfg, num_threads=args.num_threads, task=args.task)
    if args.task == 'eval':
        if not args.pred_dir:
            raise ValueError("Evaluation task requires --pred-dir argument.")
        evaluate(cfg, args)