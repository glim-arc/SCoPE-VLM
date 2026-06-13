from open_r1.prompt import scroll_llava_prompt, answer_llava_prompt
from open_r1.utils import extract_string_between
from typing import List, Any, Tuple
import random
from PIL import Image

def batch_transition_function(
    completions: List[str],
    question: str,
    images: List[Any],
    visited_map: List[List[bool]],
    page_trajectory: List[List[int]],
    note_history_list: List[str]
) -> Tuple[List[str], List[Any], List[str], List[List[bool]], List[List[int]], List[bool], List[bool]]:
    max_page = len(images)
    cur_prompts = []
    cur_images = []
    is_final_step_list = []
    is_valid_scroll_list = []
    
    for idx, completion in enumerate(completions):
        step_note = extract_string_between(completion, "<note>", "</note>")
        scroll_num = extract_string_between(completion, "<scroll>", "</scroll>")
        answer = extract_string_between(completion, "<answer>", "</answer>")
        
        current_history = visited_map[idx]

        final_step_extraction = (answer is not None)
        final_step_extraction = final_step_extraction or all(current_history)

        if any(current_history):
            current_page = page_trajectory[idx][-1]
        else:
            current_page = 0
        
        if final_step_extraction:
            next_page = -1
            cur_images.append(Image.new("RGB", (150, 150), (0, 0, 0)))
            cur_prompt = scroll_llava_prompt.replace("[Question]", "What is the color of the first page?")
            final_step = True
            is_valid_scroll_list.append(False)
            visited_map[idx] = [True] * len(visited_map[idx])
        else:
            random_flag = False
            try:
                next_page = current_page + int(scroll_num)
            except Exception:
                next_page = -1
                random_flag = True
            
            if next_page < 0 or next_page >= max_page or random_flag or current_history[next_page]:
                unvisited_indices = [i for i, visited in enumerate(current_history) if not visited]
                if len(unvisited_indices) > 0:
                    next_page = random.choice(unvisited_indices)
                else:
                    next_page = -1
            
            if next_page >= 0:
                if next_page != 0:
                    note_to_add = step_note.replace(f"Page {str(current_page)}:", "") if step_note is not None else ""
                    note_history_list[idx] += f" Page {current_page}: " + note_to_add
                current_history[next_page] = True
                image = images[next_page]
                page_trajectory[idx].append(next_page)
                cur_prompt = scroll_llava_prompt.replace("[Question]", question)
                cur_prompt = cur_prompt.replace("[Previous_Note]", note_history_list[idx])
                cur_prompt = cur_prompt.replace("[Current_page_num]", str(next_page))
                cur_prompt = cur_prompt.replace("[Total_page_num]", str(max_page))
                final_step = False
                cur_images.append(image)
                visited_map[idx] = current_history
                is_valid_scroll_list.append(True)
            else:
                cur_images.append(Image.new("RGB", (150, 150), (0, 0, 0)))
                cur_prompt = scroll_llava_prompt.replace("[Question]", "What is the color of the first page?")
                final_step = True
                is_valid_scroll_list.append(False)
        
        cur_prompts.append(cur_prompt)
        is_final_step_list.append(final_step)
    
    return cur_prompts, cur_images, note_history_list, visited_map, page_trajectory, is_final_step_list, is_valid_scroll_list
