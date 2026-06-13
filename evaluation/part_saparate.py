import json
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# 1. 경로 정의 (필요에 맞게 수정하세요)
# ─────────────────────────────────────────────────────────────
base_dir = Path(r"C:\Users\yemoy\Scope_llm\slideVQA\slidevqa_subset")

src_ev_path   = base_dir / "slidevqa_500_with_ev.jsonl"           # evidence 포함 원본
src_res_path  = base_dir / "slidevqa_results.jsonl"               # (예시 이름) 모델 추론 결과
out_front     = base_dir / "slidevqa_results_front.jsonl"         # 1–6쪽
out_middle    = base_dir / "slidevqa_results_middle.jsonl"        # 7–14쪽
out_back      = base_dir / "slidevqa_results_back.jsonl"          # 15–20쪽

# ─────────────────────────────────────────────────────────────
# 2. 원본(evidence) 파일 → {question: evidence_page} 딕셔너리 구축
# ─────────────────────────────────────────────────────────────
ev_lookup = {}
with open(src_ev_path, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        ev_lookup[data["question"].strip()] = data["evidence_page"]  # int

# ─────────────────────────────────────────────────────────────
# 3. 결과 파일 로드 & evidence page 병합
# ─────────────────────────────────────────────────────────────
front_buf, middle_buf, back_buf = [], [], []

with open(src_res_path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)

        # 결과 구조: item["doc"]["question"] 형태라고 가정
        q_text = item["doc"]["question"].strip()
        if q_text not in ev_lookup:
            # evidence 정보가 없는 경우 그대로 skip하거나 로깅
            continue

        ev_page = ev_lookup[q_text]

        # 결과 JSONL에 evidence_pages 병합 (doc 내부에 있다고 가정)
        doc = item["doc"]
        if "evidence_pages" not in doc or not isinstance(doc["evidence_pages"], list):
            doc["evidence_pages"] = [ev_page]
        else:
            if ev_page not in doc["evidence_pages"]:
                doc["evidence_pages"].append(ev_page)

        # ── 구간별 버퍼에 저장 ────────────────────────────────
        if 1 <= ev_page <= 6:
            front_buf.append(item)
        elif 7 <= ev_page <= 14:
            middle_buf.append(item)
        elif 15 <= ev_page <= 20:
            back_buf.append(item)
        # 20쪽 초과 등은 필요 시 추가 처리

# ─────────────────────────────────────────────────────────────
# 4. 버퍼 → JSONL 파일로 저장
# ─────────────────────────────────────────────────────────────
def dump_jsonl(buf, path):
    with open(path, "w", encoding="utf-8") as f:
        for obj in buf:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

dump_jsonl(front_buf,  out_front)
dump_jsonl(middle_buf, out_middle)
dump_jsonl(back_buf,   out_back)

print(f"Front(1–6)  : {len(front_buf)} 개 저장 → {out_front}")
print(f"Middle(7–14): {len(middle_buf)} 개 저장 → {out_middle}")
print(f"Back(15–20) : {len(back_buf)} 개 저장 → {out_back}")
