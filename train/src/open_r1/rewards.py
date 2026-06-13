import os
import re
from datetime import datetime

from math_verify import parse, verify
import torch

from unittest.mock import patch

from open_r1.prompt import scroll_llava_prompt, answer_llava_prompt
from open_r1.utils import extract_string_between

from anls import anls_score
from typing import List, Any, Tuple

def accuracy_reward(completions, solution, **kwargs):
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(contents, solution):
        reward = 0.0
        try:
            answer = parse(content)
            if float(verify(answer, parse(sol))) > 0:
                reward = 1.0
        except Exception:
            print("exception")
            pass

        if reward == 0.0:
            try:
                sol_match = re.search(r"(?s)<answer>(.*?)</answer>", sol)
                ground_truth = sol_match.group(1).strip() if sol_match else sol.strip()

                content_match = re.search(r"(?s)<answer>(.*?)</answer>", content)
                student_answer = content_match.group(1).strip() if content_match else content.strip()

                if student_answer == ground_truth:
                    reward = 1.0
            except Exception:
                pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a") as f:
                f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
    return rewards

def accuracy_reward_scroll(completions, solution, is_valid_scroll_list, page_trajectory, max_page_len, weight=7.0, **kwargs):
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    
    for idx, (content, sol) in enumerate(zip(contents, solution)):
        try:
            pages_read = len(page_trajectory[idx])
            ground_truth = extract_string_between(sol, "<answer>", "</answer>")
            if ground_truth == None: ground_truth = sol

            student_answer = extract_string_between(content, "<answer>", "</answer>")
            scroll_value = extract_string_between(content, "<scroll>", "</scroll>")

            if student_answer is None and scroll_value != None:
                if not is_valid_scroll_list[idx]:
                    reward = -2.0
                else:
                    reward = 2.0
                
                    if max_page_len // 3.0 * 2  < pages_read:
                        reward = 2.0 * pages_read / max_page_len

                if (len(page_trajectory) == max_page_len) and (max_page_len > 2):
                    reward = -4
            elif student_answer != None and scroll_value == None:
                score = anls_score(prediction=student_answer, gold_labels=[ground_truth])
                reward = max(0.0, weight * score)

                if len(student_answer) >= len(ground_truth) * 4:
                    reward = -1
            else:
                reward = -1
        
        except Exception:
            reward = -1
        
        rewards.append(reward)
    
    return rewards

def format_reward(completions, **kwargs):
    pattern = pattern = r"(?s)^\s*<think>.*?</think>\s*<answer>.*?"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, content) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]

def format_reward_scroll(completions, max_page_len, **kwargs) -> List[Tuple[float, str]]:
    results = []

    for completion in completions:
        content = completion[0]["content"]
        reward = 1
        classification = "None"
        
        scroll_think = extract_string_between(content, "<think>", "</think>")
        scroll_note = extract_string_between(content, "<note>", "</note>")
        scroll_value = extract_string_between(content, "<scroll>", "</scroll>")
        
        answer_content = extract_string_between(content, "<answer>", "</answer>")
        
        if (answer_content is not None) or max_page_len == 1:
            classification = "answer"
            answer_think = extract_string_between(content, "<think>", "</think>")
            if answer_think is not None:
                reward += 2
            if answer_content is not None:
                reward += 4
        elif scroll_value is not None:
            classification = "scroll"
            if scroll_think is not None:
                reward += 1
            if scroll_note is not None:
                reward += 1
            reward += 2
            if re.fullmatch(r"[+-]\d+", scroll_value.strip()):
                reward += 2
        
        if classification == "None":
            reward = 1

        if reward < 1:
            reward = 1
        elif reward > 7:
            reward = 7

        results.append(float(reward))
    return results
