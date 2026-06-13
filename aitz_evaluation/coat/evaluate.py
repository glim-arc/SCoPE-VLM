import os
import re
import json
import imagesize
import numpy as np
import pandas as pd
import Levenshtein
from collections import defaultdict
from .screen_utils import row_col_sort, enlarge_bbox, check_inside, intersect_iou


class ActionEvaluator(object):
    BBOX_PATTERN = re.compile(r'\[ *(\d+) *, *(\d+) *, *(\d+) *, *(\d+) *\]')

    def __init__(self, demo_mode, screen_mode) -> None:
        self.demo_mode = demo_mode
        self.screen_mode = screen_mode
        self._all_action_types_ = ["click", "scroll", "type", "press", "stop"]

    def action_map(self, action_api: str):
        if not action_api: return None
        action_api = action_api.lower()
        if action_api.startswith("click"): return "click"
        if action_api.startswith("press"): return "press"
        if action_api == "input": return "type" 
        if action_api.startswith("type"): return "type"
        for act_type in self._all_action_types_:
            if act_type in action_api: return act_type
        return None

    def _parse_action_(self, pred, w, h):
        action = pred.get('model_prediction', {}) 
        if not action: return (None,) * 6

        pd_action_type = self.action_map(action.get('ACTION', None))
        pd_action_args = action.get('ARGS', {})
        if not isinstance(pd_action_args, dict): pd_action_args = {}

        pd_action_idx = pd_action_args.get('idx', None)
        if pd_action_idx is not None:
            try: pd_action_idx = int(pd_action_idx)
            except (ValueError, TypeError): pd_action_idx = None
        
        pd_action_direction = pd_action_args.get('direction', None)
        pd_action_text = pd_action_args.get('text', "")
        
        pd_action_button = None
        if pd_action_type == "press":
            pd_action_button = pd_action_args.get('button') or pd_action_args.get('key')
        
        pd_action_bbox = None

        return pd_action_type, pd_action_bbox, pd_action_idx, \
               pd_action_direction, pd_action_text, pd_action_button

    def _parse_answer_(self, gt):
        gt_action = gt.get('gt_action')
        if not gt_action:
            return None, None, [], None, "", "", ""

        gt_action_type = self.action_map(gt_action.get('ACTION', ''))
        gt_action_args = gt_action.get('ARGS', {})
        if not isinstance(gt_action_args, dict): gt_action_args = {}
        
        gt_action_text = gt_action_args.get('text', "")
        gt_action_direction = gt_action_args.get('direction', "")
        gt_action_button = gt_action_args.get('button') or gt_action_args.get('key', "")
        
        gt_action_idx = None
        if gt_action_type == 'click':
            try:
                gt_action_idx = int(gt_action_args.get('idx'))
            except (ValueError, TypeError, KeyError):
                gt_action_idx = None

        gt_action_xy_dummy = [0, 0]
        gt_cand_nodes = [] 
        
        return gt_action_type, gt_action_xy_dummy, gt_cand_nodes, gt_action_idx, \
               gt_action_text, gt_action_button, gt_action_direction

    def __call__(self, gt, pred):
        subset, episode_id, step_id = gt['subset'], gt['episode_id'], gt['step_id']
        
        w, h = 0, 0 
        gt_action_type, _, _, gt_action_idx, \
            gt_action_text, gt_action_button, gt_action_direction = self._parse_answer_(gt)
        
        pd_action_type, _, pd_action_idx, \
            pd_action_direction, pd_action_text, pd_action_button = self._parse_action_(pred, w, h)

        hit_format = pd_action_type is not None
        type_match = (hit_format and gt_action_type == pd_action_type)

        exact_match = False
        pd_action_detail = None
        text_dist = None

        if type_match:
            if pd_action_type == "click":
                pd_action_detail = {"idx": pd_action_idx}
                exact_match = (pd_action_idx is not None and gt_action_idx is not None and pd_action_idx == gt_action_idx)
            
            elif pd_action_type == "scroll":
                pd_action_detail = pd_action_direction
                exact_match = (pd_action_direction and gt_action_direction and pd_action_direction.lower() == gt_action_direction.lower())

            elif pd_action_type == "type":
                pd_action_detail = pd_action_text
                gt_safe, pd_safe = gt_action_text or "", pd_action_text or ""
                text_dist = Levenshtein.ratio(pd_safe.lower(), gt_safe.lower())
                exact_match = (text_dist > 0.8)

            elif pd_action_type == "press":
                pd_action_detail = pd_action_button
                exact_match = (pd_action_button and gt_action_button and pd_action_button.lower() == gt_action_button.lower())

            elif pd_action_type == "stop":
                pd_action_detail = "stop"
                exact_match = True

        gt_action_detail = {
            "click": {"idx": gt_action_idx}, "scroll": gt_action_direction, 
            "type": gt_action_text, "press": gt_action_button, "stop": "stop"
        }.get(gt_action_type)

        return {
            "subset": subset, "episode_id": episode_id, "step_id": step_id,
            "answer": {"action_type": gt_action_type, "action_detail": gt_action_detail},
            "pred": {"action_type": pd_action_type, "action_detail": pd_action_detail},
            "type_match": type_match, "exact_match": exact_match, 
            "text_dist": text_dist, "format_hit": hit_format
        }
    
    def compute_episode_metrics(self, episode_results):
        if not episode_results: return {"success_rate": 0.0, "goal_progress": 0.0}
        success, progress = [], []
        for __, eplist in episode_results.items():
            if not eplist: continue
            ep_success = all(ex['exact_match'] is True for ex in eplist)
            ep_progress = sum(ex['exact_match'] or 0 for ex in eplist) / len(eplist)
            success.append(ep_success)
            progress.append(ep_progress)
        
        if not success: return {"success_rate": 0.0, "goal_progress": 0.0}
        return {"success_rate": round(sum(success) / len(success), 4),
                "goal_progress": round(sum(progress) / len(progress), 4)}

    def compute_atomic_metrics(self, step_results):
        recorder = defaultdict(lambda: {'count': 0, 'type_match': 0, 'exact_match': 0, 'text_dist': []})
        recorder['total'] = {'count': 0, 'type_match': 0, 'exact_match': 0, "hit": 0}

        for step in step_results:
            recorder['total']['count'] += 1
            recorder['total']['hit'] += step['format_hit']
            
            gt_action_type_str = step.get('answer', {}).get('action_type')
            if gt_action_type_str is None:
                continue

            action_key = gt_action_type_str.upper()
            recorder[action_key]['count'] += 1
            recorder[action_key]['type_match'] += (step.get('type_match') or 0)
            recorder[action_key]['exact_match'] += (step.get('exact_match') or 0)

            recorder['total']['type_match'] += (step.get('type_match') or 0)
            recorder['total']['exact_match'] += (step.get('exact_match') or 0)
            
            if action_key == 'TYPE' and step['text_dist'] is not None:
                recorder[action_key]['text_dist'].append(step['text_dist'])

        scores = {}
        for metric_key in ['total', 'CLICK', 'SCROLL', 'PRESS', 'STOP', 'TYPE']:
            count = recorder[metric_key]['count']
            if metric_key == 'total':
                 count = recorder['total']['count'] 
            scores[metric_key] = {}
            if count > 0:
                if metric_key == 'total':
                    scores['total']['hit_rate'] = round(recorder['total']['hit'] / count, 4)
                scores[metric_key]['type_acc'] = round(recorder[metric_key]['type_match'] / count, 4)
                scores[metric_key]['exact_acc'] = round(recorder[metric_key]['exact_match'] / count, 4)
            else: 
                if metric_key == 'total': scores['total']['hit_rate'] = 0.0
                scores[metric_key]['type_acc'] = 0.0
                scores[metric_key]['exact_acc'] = 0.0
        
        if recorder['TYPE']['text_dist']:
            scores['TYPE']['text_dist'] = round(sum(recorder['TYPE']['text_dist']) / len(recorder['TYPE']['text_dist']), 4)
        
        return scores