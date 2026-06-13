"""
slideVQA Front / Middle / Back 평균 ANLS · Accuracy 계산 스크립트
────────────────────────────────────────────────────────────────
- evidence 1–6   → slidevqa_results_front.jsonl
- evidence 7–14  → slidevqa_results_middle.jsonl
- evidence 15–20 → slidevqa_results_back.jsonl
"""

from pathlib import Path
import json

#####################################################################
# 0. 사용자가 제공한 레벤슈타인 거리 함수 그대로 사용
#####################################################################
def levenshtein_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(
                    1 + min(distances[i1], distances[i1 + 1], distances_[-1])
                )
        distances = distances_
    return distances[-1]


#####################################################################
# 1. Evaluator 클래스 & 집계 함수
#####################################################################
class Evaluator:
    def __init__(self, case_sensitive: bool = False):
        self.case_sensitive = case_sensitive
        self.get_edit_distance = levenshtein_distance
        self.anls_threshold = 0.5

    def get_metrics(self, gt_answers, preds):
        acc_list, anls_list = [], []
        for gt_item, pred in zip(gt_answers, preds):
            gt_norm = [self._prep(x) for x in gt_item]
            pred_norm = self._prep(pred)

            acc_list.append(self._calc_accuracy(gt_norm, pred_norm))
            anls_list.append(self._calc_anls(gt_norm, pred_norm))
        return {"accuracy": acc_list, "anls": anls_list}

    # ── private ─────────────────────────────────────────────
    def _prep(self, s):
        return s.strip() if self.case_sensitive else s.lower().strip()

    def _calc_accuracy(self, gt_list, pred):
        return 0 if pred == "none" else int(pred in gt_list)

    def _calc_anls(self, gt_list, pred):
        if not pred or pred == "none":
            return 0.0
        sims = [
            1 - self.get_edit_distance(g, pred) / max(len(g), len(pred))
            for g in gt_list
        ]
        best = max(sims)
        return best if best >= self.anls_threshold else 0.0


def slideVQA_aggregate_results_anls(records: list) -> float:
    gt = [r["answer"] for r in records]
    pd = [r["pred_answer"] for r in records]
    m = Evaluator().get_metrics(gt, pd)["anls"]
    return sum(m) / len(m) if m else 0.0


def slideVQA_aggregate_results_accuracy(records: list) -> float:
    gt = [r["answer"] for r in records]
    pd = [r["pred_answer"] for r in records]
    m = Evaluator().get_metrics(gt, pd)["accuracy"]
    return sum(m) / len(m) if m else 0.0


#####################################################################
# 2. JSONL → 평가용 레코드 변환
#####################################################################
def load_for_eval(jsonl_path: Path):
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)

            # 정답 추출
            ans = (
                obj.get("answer")
                or obj.get("answers")
                or obj.get("doc", {}).get("answer")
            )
            if ans is None:
                raise KeyError("'answer' 키를 찾을 수 없음")
            if isinstance(ans, str):
                ans = [ans]

            # 예측 추출
            pred = obj.get("pred_answer") or obj.get("filtered_resps", ["none"])[0]
            records.append({"answer": ans, "pred_answer": pred})
    return records


#####################################################################
# 3. 파일 경로 설정 (필요 시 수정)
#####################################################################
base_dir = Path(r"C:\Users\yemoy\Scope_llm\slideVQA\slidevqa_subset")
front  = base_dir / "slidevqa_result_serial_front.jsonl"      # 1‒6
middle = base_dir / "slidevqa_result_serial_middle.jsonl"     # 7‒14
back   = base_dir / "slidevqa_results_serial_back.jsonl" 

#####################################################################
# 4. 구간별 평가
#####################################################################
for tag, path in [("Front (1-6)", front), ("Middle(7-14)", middle), ("Back (15-20)", back)]:
    if not path.exists():
        print(f"⚠️  {tag}: 파일이 없습니다 → {path}")
        continue

    recs = load_for_eval(path)
    print(
        f"{tag:<12} | 샘플 {len(recs):4d}개 | "
        f"ANLS = {slideVQA_aggregate_results_anls(recs):.4f} | "
        f"Accuracy = {slideVQA_aggregate_results_accuracy(recs):.4f}"
    )
