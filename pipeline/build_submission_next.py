#!/usr/bin/env python3
"""Create the next candidate archive from an existing manifest plus audited overrides."""

import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent; SUB=ROOT/"submissions"
def sha(b):return hashlib.sha256(b).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--source-version",required=True);ap.add_argument("--version",required=True);ap.add_argument("--override",action="append",required=True,help="TASK:MODEL:REPORT");ap.add_argument("--risk",default="low: audited semantics-preserving rewrite");ap.add_argument("--incremental-report",action="store_true",help="Report gains are relative to the source archive, not the original baseline")
 a=ap.parse_args();src=SUB/f"submission_candidate_20260711_{a.source_version}.zip";sm=SUB/f"submission_candidate_20260711_{a.source_version}_manifest.json";out=SUB/f"submission_candidate_20260711_{a.version}.zip";mp=SUB/f"submission_candidate_20260711_{a.version}_manifest.json"
 prev=json.loads(sm.read_text());old={x["task"]:x for x in prev["overrides"]};repl={};delta=0.;reports=[]
 for spec in a.override:
  ts,model,report=spec.split(":",2);task=int(ts);raw=(ROOT/model).read_bytes();data=json.loads((ROOT/report).read_text());row=next(x for x in data["improvements"] if x["task"]==task);assert sha(raw)==row["sha256"]
  prior_gain=old.get(task,{"gain":0})["gain"]
  if a.incremental_report:
   delta+=row["gain"];cumulative_gain=prior_gain+row["gain"]
  else:
   delta+=row["gain"]-prior_gain;cumulative_gain=row["gain"]
  old[task]={"task":task,"cost":row["cost"],"gain":cumulative_gain,"sha256":row["sha256"]};repl[f"task{task:03d}.onnx"]=raw;reports.append(report)
 with zipfile.ZipFile(src) as zin,zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as zout:
  assert zin.namelist()==[f"task{i:03d}.onnx" for i in range(1,401)]
  for name in zin.namelist():
   info=zipfile.ZipInfo(name,(2026,7,11,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;zout.writestr(info,repl.get(name,zin.read(name)),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
 with zipfile.ZipFile(out) as z:assert len(z.infolist())==400 and z.testzip() is None
 changed=sorted(old);man=dict(prev);man.update({"archive":out.name,"archive_sha256":sha(out.read_bytes()),"candidate_local_points":prev["candidate_local_points"]+delta,"expected_local_gain":prev["expected_local_gain"]+delta,"unchanged_tasks":400-len(changed),"overrides":[old[k] for k in changed],"risk":{**prev["risk"],f"{a.version}_overrides":a.risk},"validation":{**prev["validation"],"changed_models":changed,"override_audits":prev["validation"]["override_audits"]+reports},"submitted":False});mp.write_text(json.dumps(man,indent=2)+"\n");print(out,man["archive_sha256"]);print("local_points",man["candidate_local_points"],"gain",man["expected_local_gain"])
if __name__=="__main__":main()
