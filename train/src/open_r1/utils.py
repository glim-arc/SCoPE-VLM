from typing import Optional

def extract_string_between(text: str, start_string: str, end_string: str) -> Optional[str]:
    try:
        start_index = text.index(start_string) + len(start_string)
        end_index = text.index(end_string, start_index)
        return text[start_index:end_index]
    except ValueError:
        return None
