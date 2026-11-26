"""Score final answers only (Hits@Hard and F1); accepts MetaMine full generations."""
import argparse, json, re
from pathlib import Path

def norm(x): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", x.casefold())).strip()
def final(text):
    # MetaMine's final answer follows </think>; No-CoT is already answer-only.
    return text.rsplit("</think>", 1)[-1].strip()
def values(text): return {norm(x) for x in final(text).split(",") if norm(x)}
def read(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).suffix==".json" else [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]
    return {r["id"]:r for r in raw}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--gold", required=True); ap.add_argument("--predictions", required=True); ap.add_argument("--output", required=True); a=ap.parse_args()
    gold,pred=read(a.gold),read(a.predictions)
    if set(gold)!=set(pred): raise SystemExit(f"IDs differ: gold={len(gold)}, predictions={len(pred)}")
    hh=f1=0.; rows=[]
    for qid,g in gold.items():
        p=values(pred[qid].get("response", pred[qid].get("prediction", ""))); ans={norm(x) for x in g["answers"]}; hard=norm(g["hard_answer"])
        hit=float(hard in p); precision=len(p&ans)/len(p) if p else 0.; recall=len(p&ans)/len(ans) if ans else 0.; score=2*precision*recall/(precision+recall) if precision+recall else 0.
        hh+=hit; f1+=score; rows.append({"id":qid,"final_answer":final(pred[qid].get("response", pred[qid].get("prediction", ""))),"Hits@Hard":hit,"F1":score})
    report={"n":len(gold),"Hits@Hard":hh/len(gold),"F1":f1/len(gold),"per_question":rows}
    Path(a.output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"n={report['n']}  Hits@Hard={report['Hits@Hard']:.4f}  F1={report['F1']:.4f}")
if __name__=="__main__": main()
