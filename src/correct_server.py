"""Small local web tool to listen to segments and correct their transcripts.

    python src/correct_server.py --annotator aldoy --speakers S01 S02 S03 S04

Open http://localhost:8000. Every saved segment (even if the text is unchanged) is written
to data/corrections/<annotator>.csv and counts as reviewed. Run build_manifest.py
afterwards to apply the corrections. Write numbers as words (21 -> dua puluh hiji) and
keep tags such as [NAME] and [laugh]. Use [unclear] for parts you cannot make out.
"""
import argparse
import io
import json
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common import CORPUS, MANIFEST, ROOT, SR, read_csv, write_csv


def read_wav_segment(path, start, end):
    with wave.open(str(path), "rb") as w:
        w.setpos(int(start * SR))
        frames = w.readframes(int((end - start) * SR))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(w.getnchannels())
            out.setsampwidth(w.getsampwidth())
            out.setframerate(w.getframerate())
            out.writeframes(frames)
        return buf.getvalue()

PAGE = """<!doctype html><meta charset=utf-8><title>Koreksi transkrip</title>
<style>body{font:16px system-ui;max-width:760px;margin:24px auto;padding:0 16px}
textarea{width:100%;height:130px;font:18px system-ui;padding:8px;box-sizing:border-box}
button{font:inherit;padding:8px 14px;margin:6px 6px 0 0}#meta{color:#555;margin:8px 0}
.ok{color:#080}</style>
<h2>Koreksi transkrip</h2><div id=meta></div><audio id=au controls autoplay style=width:100%></audio>
<textarea id=tx></textarea>
<div><button id=prev>&larr; Sebelumnya</button><button id=replay>Putar ulang (Ctrl+Spasi)</button>
<button id=save><b>Simpan &amp; lanjut (Ctrl+Enter)</b></button><button id=skip>Lewati &rarr;</button>
<label><input type=checkbox id=todo checked> hanya yang belum diperiksa</label></div>
<p>Tulis angka dengan kata. Tag: [NAME] nama orang, [laugh] tawa, [noise], [unclear] tidak jelas.</p>
<script>
let rows=[],i=0;const $=id=>document.getElementById(id);
const vis=()=>rows.map((r,k)=>k).filter(k=>!$('todo').checked||!rows[k].reviewed);
async function load(){rows=await (await fetch('/api/rows')).json();i=vis()[0]??0;show()}
function show(){if(!rows.length)return;const r=rows[i],done=rows.filter(x=>x.reviewed).length;
$('meta').innerHTML=`${r.segment_id} &middot; ${r.speaker} &middot; ${(+r.end-+r.start).toFixed(1)} dtk &middot; diperiksa ${done}/${rows.length}`+(r.reviewed?' <span class=ok>&#10003;</span>':'');
$('au').src='/seg/'+r.segment_id+'.wav';$('tx').value=r.text;$('tx').focus()}
function go(d){const v=vis(),p=v.indexOf(i);i=d>0?(v.find(k=>k>i)??i):([...v].reverse().find(k=>k<i)??i);show()}
async function save(){const r=rows[i];r.text=$('tx').value.trim();r.reviewed=true;
await fetch('/api/save',{method:'POST',body:JSON.stringify({segment_id:r.segment_id,text:r.text})});go(1)}
$('save').onclick=save;$('skip').onclick=()=>go(1);$('prev').onclick=()=>go(-1);$('replay').onclick=()=>{$('au').currentTime=0;$('au').play()};
$('todo').onchange=()=>{i=vis()[0]??i;show()};
document.onkeydown=e=>{if(e.ctrlKey&&e.key=='Enter'){e.preventDefault();save()}if(e.ctrlKey&&e.key==' '){e.preventDefault();$('replay').click()}};
load();</script>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--speakers", nargs="+", required=True)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    out = ROOT / "data" / "corrections" / f"{a.annotator}.csv"
    mine = {r["segment_id"]: r["text"] for r in read_csv(out)} if out.exists() else {}
    rows = [r for r in read_csv(MANIFEST) if r["speaker"] in a.speakers]
    by_id = {r["segment_id"]: r for r in rows}

    class H(BaseHTTPRequestHandler):
        def send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/rows":
                data = [{"segment_id": r["segment_id"], "speaker": r["speaker"], "start": r["start"],
                         "end": r["end"], "text": mine.get(r["segment_id"], r["text"]),
                         "reviewed": r["segment_id"] in mine} for r in rows]
                self.send(json.dumps(data).encode(), "application/json")
            elif self.path.startswith("/seg/") and self.path.endswith(".wav"):
                r = by_id.get(self.path[5:-4])
                if not r:
                    return self.send(b"not found", "text/plain", 404)
                wav_bytes = read_wav_segment(Path(a.corpus) / r["audio"], float(r["start"]), float(r["end"]))
                self.send(wav_bytes, "audio/wav")
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/api/save":
                return self.send(b"not found", "text/plain", 404)
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if d["segment_id"] not in by_id:
                return self.send(b"unknown segment", "text/plain", 400)
            mine[d["segment_id"]] = " ".join(d["text"].split())
            write_csv(out, [{"segment_id": k, "text": v} for k, v in sorted(mine.items())], ["segment_id", "text"])
            self.send(b"ok", "text/plain")

        def log_message(self, *args):
            pass

    print(f"{len(rows)} segments ({', '.join(a.speakers)}), {sum(r['segment_id'] in mine for r in rows)} already reviewed")
    print(f"open http://localhost:{a.port}  (saves to {out})")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
