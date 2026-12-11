"""Retrieval-only check (no chat model). GOLD = my reading of the policies; verify it."""
import csv
import sys

from app.retrieve import Retriever

GOLD = {  # sections that SHOULD be retrieved; [] = answer not in the documents
    1: ["01_annual_leave_policy#3"],
    2: ["01_annual_leave_policy#5"],
    3: ["02_sick_leave_policy#3"],
    4: ["03_remote_and_hybrid_work_policy#1"],
    5: ["04_business_travel_policy#2"],
    6: ["05_expense_reimbursement_policy#2"],
    7: ["06_it_equipment_and_security_policy#2"],
    8: ["07_learning_and_development_policy#1"],
    9: ["08_parental_leave_policy#2"],
    10: ["09_code_of_conduct_gifts_policy#2"],
    11: ["04_business_travel_policy#4", "05_expense_reimbursement_policy#3"],
    12: ["07_learning_and_development_policy#4", "01_annual_leave_policy#6"],
    13: [], 14: [], 15: [],
}

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
with open("data/test_questions.csv", encoding="utf-8", newline="") as f:
    questions = [(int(r["id"]), r["question"]) for r in csv.DictReader(f)]

r = Retriever()
for qid, q in questions:
    hits = [(f"{c.doc_id}#{c.section}", s) for c, s in r.search(q, k)]
    got = [h for h, _ in hits]
    gold = GOLD[qid]
    status = "n/a (should refuse)" if not gold else (
        "HIT" if all(g in got for g in gold) else "MISS")
    print(f"Q{qid:<2} {status:<20} top score {hits[0][1]:.3f}")
    print("    ", ", ".join(f"{h} {s:.2f}" for h, s in hits))
