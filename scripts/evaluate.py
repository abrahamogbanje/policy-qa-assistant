"""Run the 15 questions against the RUNNING service and write results.csv.

The 'outcome' column is only a SUGGESTION from a heuristic (key facts present +
expected sections cited). The contract wants YOUR judgement: read every answer
and edit results.csv where you disagree.
EXPECT is my reading of the policies; it lives here only, never in the app.
"""
import csv
import os
import re
import sys
import time
from pathlib import Path

import requests

from app.ingest import load_chunks
from app.validate import normalize

URL = os.environ.get("EVAL_URL", "http://localhost:8000")
QFILE = os.environ.get("QUESTIONS", "data/test_questions.csv")
OUT = os.environ.get("OUT_PREFIX", "")  # e.g. "eval/extra_"
# id -> sections that should be cited, key facts the answer should contain
# (lower-case, commas removed). Ids missing here should be REFUSED.
EXPECT = {
    1: (["01_annual_leave_policy#3"], ["20"]),
    2: (["01_annual_leave_policy#5"], ["5", "31 march"]),
    3: (["02_sick_leave_policy#3"], ["2", "consecutive"]),
    4: (["03_remote_and_hybrid_work_policy#1"], ["tuesday", "thursday"]),
    5: (["04_business_travel_policy#2"], ["21"]),
    6: (["05_expense_reimbursement_policy#2"], ["30 days"]),
    7: (["06_it_equipment_and_security_policy#2"], ["24 hours", "it support"]),
    8: (["07_learning_and_development_policy#1"], ["400000"]),
    9: (["08_parental_leave_policy#2"], ["10 working days"]),
    10: (["09_code_of_conduct_gifts_policy#2"], ["declar", "5 working days"]),
    11: (["04_business_travel_policy#4", "05_expense_reimbursement_policy#3"], ["80000", "finance"]),
    12: (["07_learning_and_development_policy#4", "01_annual_leave_policy#6"], ["150000", "daily rate"]),
    # extra set (data/extra_questions.csv); 105, 106, 107, 109 should be REFUSED
    101: (["02_sick_leave_policy#1"], ["cannot", "carried over"]),
    102: (["03_remote_and_hybrid_work_policy#3"], ["25000"]),
    103: (["06_it_equipment_and_security_policy#4"], ["not"]),
    104: (["10_working_hours_and_overtime_policy#3"], ["lieu"]),
    108: (["03_remote_and_hybrid_work_policy#2"], ["10 working days"]),
}


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()


def judge(qid, status, body, source):
    """-> (outcome, problems, citations_valid, warnings)"""
    if status != 200:
        return "incorrect", f"HTTP {status}: {body.get('error', '')}", None, []
    answered, answer = body.get("answered"), body.get("answer", "")
    cits = body.get("citations", [])
    pairs = [f"{c['doc_id']}#{c['section']}" for c in cits]
    valid = all(normalize(c["quote"]) in source.get((c["doc_id"], c["section"]), "\0") for c in cits)
    exp = EXPECT.get(qid)
    if exp is None:
        if answered:
            return "missed_refusal", "answered although the documents do not contain this", valid, []
        return "correct_refusal", "", valid, []
    if not answered:
        return "wrong_refusal", "refused but the answer is in the documents", valid, []
    sections, facts = exp
    a = squash(answer)
    miss_f = [f for f in facts if f not in a]
    miss_s = [s for s in sections if s not in pairs]
    problems = []
    if miss_f:
        problems.append(f"answer lacks expected facts {miss_f}")
    if miss_s:
        problems.append(f"did not cite {miss_s}")
    if not valid:
        problems.append("a citation quote was not found in its source")
    support = squash(" ".join(c["quote"] for c in cits) + " " + body.get("question", ""))
    nums = {squash(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", answer)}
    warnings = sorted(n for n in nums if n and n not in support)
    if not miss_f and not miss_s and valid:
        return "correct", "", valid, warnings
    if len(miss_f) < len(facts):
        return "partially_correct", "; ".join(problems), valid, warnings
    return "incorrect", "; ".join(problems), valid, warnings


def main():
    source = {(c.doc_id, c.section): normalize(c.text) for c in load_chunks("policies")}
    with open(QFILE, encoding="utf-8", newline="") as f:
        questions = [(int(r["id"]), r["question"]) for r in csv.DictReader(f)]
    rows, detail = [], []
    for qid, q in questions:
        t0 = time.time()
        try:
            r = requests.post(f"{URL}/ask", json={"question": q}, timeout=65)
            status, body = r.status_code, r.json()
        except (requests.RequestException, ValueError) as e:
            status, body = 0, {"error": f"{type(e).__name__}"}
        dt = time.time() - t0
        outcome, problems, valid, warns = judge(qid, status, body, source)
        cits = body.get("citations", []) if status == 200 else []
        pairs = list(dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in cits))
        rows.append({"id": qid, "question": q,
                     "answered": str(body["answered"]).lower() if status == 200 else "",
                     "answer": body.get("answer", body.get("error", "")),
                     "citations": ";".join(pairs), "outcome": outcome, "notes": problems})
        detail.append({"id": qid, "http": status, "latency_s": f"{dt:.1f}",
                       "citations_valid": valid, "uncited_numbers": " ".join(warns),
                       "quotes": " | ".join(c["quote"] for c in cits)})
        flag = f"  [check numbers: {' '.join(warns)}]" if warns else ""
        print(f"Q{qid:<2} {outcome:<18} {dt:5.1f}s  {';'.join(pairs)}{flag}")
    for name, data in ((f"{OUT}results.csv", rows), (f"{OUT}results_detail.csv", detail)):
        with open(name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print("\nSUGGESTED counts (review and correct results.csv yourself):")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    lat = [float(d["latency_s"]) for d in detail]
    print(f"latency: mean {sum(lat)/len(lat):.1f}s, max {max(lat):.1f}s")


if __name__ == "__main__":
    sys.exit(main())
