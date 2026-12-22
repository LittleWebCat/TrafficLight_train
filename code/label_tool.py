#!/usr/bin/env python3
"""Traffic-light labelling, stage 3 (manual): a local web page to label the lights by hand.

Replaces the VLM (vlm_colour.py). Two modes:

TRACKS (key T): every light stage 2 tracked (tracks.json), one at a time, as a filmstrip of crops along the track,
prefilled with the trained model's guess (model_prelabel.json, from model_prelabel.py; otherwise the stage-2 lamp-hue
guess, unreliable on this camera). Check it and fix it: you set what the light is for the whole track or a part of it
(a colour change). Saved to manual_labels.json. 'Show: model unsure' lists the tracks where the model's frames disagree
with its own guess (agreement < 60%): look at those hardest.
  1 red  2 yellow  3 green      a vehicle signal facing the car with that lamp lit
  4 unlit                       a vehicle signal facing the car, no lamp clearly lit
  5 back_or_side  6 pedestrian  class 'other' in training
  7 not_light                   a false box: no label (background)
  0 skip                        unsure: those frames are left out of the training set
  click a crop = select, shift-click = range, no selection = whole track; Enter = save and next unlabelled track;
  z undo, Esc clear selection, a select all, up / down (k / j) previous / next track, f = open this frame in MISSED.

MISSED LIGHTS (key F): the drive frame by frame (the stage-1 frames) with every tracked box drawn, to add the lights
the teachers missed. Drag on the image to draw a box: a new light, or a new keyframe of the selected one. Boxes between
two keyframes of a light are interpolated, so draw a light every few frames (wherever the box drifts) and step on.
Dashed grey boxes are teacher detections that stage 2 did not keep: click one to use it as the box. Each keyframe
carries a state that holds until the next keyframe (1-7 / 0 as above on the selected light; shift+key for the whole
light). Left / right (a / d) one frame, shift = 10; h / shift+h next / previous frame with a hint nobody has handled;
Delete removes the keyframe on this frame, shift+Delete the whole light; Esc / n deselect (the next drawing starts a
new light); z undo. Coloured dashed boxes marked 'model' are lights the trained model found that no track covers
(model_prelabel.json): click one to accept it as a drawn light (then check its states), x rejects it, p / shift+p jump to
the next / previous one. Saved to manual_boxes.json (rejections to model_rejected.json); build_dataset.py adds these boxes and drops any tracked box that
overlaps one (IoU >= 0.3) on the same frame, so a drawn box also replaces a bad tracked one.

  python code/label_tool.py --dataset data/labels/20261126_102933 --recording /home/adas/Desktop/20261126_102933
  then open http://localhost:8765
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

STATES = ['red', 'yellow', 'green', 'unlit', 'back_or_side', 'pedestrian', 'not_light', 'skip']
SUGGEST = {'red': 'red', 'yellow': 'yellow', 'green': 'green', 'dark': 'unlit'}  # stage-2 colour -> state
FPS = 30.0
HINT_IOU = 0.3  # a teacher box overlapping a tracked box this much is that track, not a hint


def read_jsonl(path):
    """Records of a JSON-lines file; a line cut off by a crash or power loss is skipped."""
    out = []
    for line in Path(path).open():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=0))
    os.replace(tmp, path)


class Store:
    def __init__(self, dataset, recording):
        self.recording = recording
        self.path = dataset / 'manual_labels.json'
        self.boxes_path = dataset / 'manual_boxes.json'
        data = json.loads((dataset / 'tracks.json').read_text())
        self.frames = data['frames']
        self.k_of = {f: k for k, f in enumerate(self.frames)}
        self.tracks = {t['track']: t for t in data['tracks']}
        self.labels = json.loads(self.path.read_text()) if self.path.exists() else {}
        pp = dataset / 'model_prelabel.json'
        self.model = json.loads(pp.read_text()) if pp.exists() else {'tracks': {}, 'proposals': []}
        self.rejected_path = dataset / 'model_rejected.json'
        self.lock = threading.Lock()
        stale = [k for k, v in self.labels.items() if not self.matches(int(k), v)]
        if stale:
            print(f'WARNING: {len(stale)} saved labels do not match tracks.json (stage 2 was rerun?); they are ignored '
                  f'in the page and kept in the file until overwritten', flush=True)
        # per stage-1 frame: the tracked boxes on it and the teacher boxes no track kept (hints for missed lights)
        on = defaultdict(list)
        for tid, t in self.tracks.items():
            for i, (fi, b) in enumerate(zip(t['fi'], t['boxes'])):
                on[fi].append([tid, i, [round(v, 1) for v in b]])
        teacher = {r['file']: r['boxes'] for r in read_jsonl(dataset / 'teacher_boxes.jsonl')}
        hints = []
        for k, f in enumerate(self.frames):
            hints.append([[*[round(v, 1) for v in b['box']], round(max(b['conf'].values()), 3)]
                          for b in teacher.get(f, []) if all(iou(b['box'], tb[2]) < HINT_IOU for tb in on[k])])
        props = []
        for p in self.model['proposals']:
            keys = [{**x, 'k': self.k_of[x['file']]} for x in p['keys'] if x['file'] in self.k_of]
            if keys:
                props.append({'id': p['id'], 'conf': p['conf'], 'n': p['n'], 'keys': keys})
        self.frame_meta = json.dumps({'files': self.frames, 'tracks': [on[k] for k in range(len(self.frames))],
                                      'hints': hints, 'props': props}, separators=(',', ':')).encode()

    def matches(self, tid, lab):
        t = self.tracks.get(tid)
        return t is not None and lab.get('first') == t['frames'][0] and lab.get('n') == len(t['frames'])

    def summary(self):
        out = []
        for tid, t in sorted(self.tracks.items(), key=lambda kv: kv[1]['frames'][0]):
            lab = self.labels.get(str(tid))
            frame_no = int(Path(t['frames'][0]).stem)
            g = self.model['tracks'].get(str(tid))
            if g and g['first'] == t['frames'][0] and g['n'] == len(t['frames']):
                suggest, src, agree = g['segments'], 'model', g['agree']
            else:
                suggest, src, agree = [{'from': s['from'], 'to': s['to'], 'state': SUGGEST[s['colour']]}
                                       for s in t['segments']], 'stage2', None
            out.append({'id': tid, 'n': len(t['frames']), 'k0': t['fi'][0], 'start_s': round(frame_no / FPS, 1),
                        'suggest': suggest, 'src': src, 'agree': agree,
                        'label': lab['segments'] if lab and self.matches(tid, lab) else None,
                        'box_h': round(float(np.median([b[3] - b[1] for b in t['boxes']])), 1)})
        return out

    def save(self, tid, segments):
        t = self.tracks[tid]
        n = len(t['frames'])
        assert segments and segments[0]['from'] == 0 and segments[-1]['to'] == n - 1
        assert all(s['state'] in STATES for s in segments)
        with self.lock:
            self.labels[str(tid)] = {'first': t['frames'][0], 'n': n, 'segments': segments, 'time': time.time()}
            write_json(self.path, self.labels)

    def manual(self):
        """Drawn lights with each keyframe's index in this frame list (keyframes on unknown frames are dropped)."""
        d = json.loads(self.boxes_path.read_text()) if self.boxes_path.exists() else {'tracks': []}
        out = []
        for t in d['tracks']:
            keys = sorted(({**x, 'k': self.k_of[x['file']]} for x in t['keys'] if x['file'] in self.k_of), key=lambda x: x['k'])
            if keys:
                out.append({'id': t['id'], 'keys': keys})
        return out

    def rejected(self):
        return json.loads(self.rejected_path.read_text())['ids'] if self.rejected_path.exists() else []

    def save_rejected(self, ids):
        assert all(isinstance(i, str) for i in ids)
        with self.lock:
            write_json(self.rejected_path, {'ids': sorted(set(ids)), 'time': time.time()})

    def save_manual(self, tracks):
        clean = []
        for t in tracks:
            keys = []
            for x in t['keys']:
                assert x['file'] in self.k_of and x['state'] in STATES and len(x['box']) == 4
                x0, y0, x1, y1 = (round(float(v), 1) for v in x['box'])
                assert x1 > x0 and y1 > y0
                keys.append({'file': x['file'], 'box': [x0, y0, x1, y1], 'state': x['state']})
            if keys:
                clean.append({'id': str(t['id']), 'keys': sorted(keys, key=lambda x: self.k_of[x['file']])})
        with self.lock:
            write_json(self.boxes_path, {'tracks': clean, 'time': time.time()})

    @lru_cache(maxsize=128)
    def image(self, rel):
        return cv2.imread(str(self.recording / rel))

    def crop(self, tid, i, px):
        t = self.tracks[tid]
        img = self.image(t['frames'][i])
        x0, y0, x1, y1 = t['boxes'][i]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(1.5 * max(x1 - x0, y1 - y0), 24)
        X0, Y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
        X1, Y1 = int(min(cx + half, img.shape[1])), int(min(cy + half, img.shape[0]))
        c = img[Y0:Y1, X0:X1]
        s = px / max(c.shape[:2])
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        m = 2  # outline just outside the box so the lamps stay visible
        cv2.rectangle(c, (int((x0 - X0) * s) - m, int((y0 - Y0) * s) - m), (int((x1 - X0) * s) + m, int((y1 - Y0) * s) + m),
                      (255, 0, 255), 1)
        return cv2.copyMakeBorder(c, 0, px - c.shape[0], 0, px - c.shape[1], cv2.BORDER_CONSTANT)

    def frame(self, tid, i):
        t = self.tracks[tid]
        img = self.image(t['frames'][i]).copy()
        x0, y0, x1, y1 = (int(round(v)) for v in t['boxes'][i])
        cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (255, 0, 255), 2)
        return img


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store' if ctype.startswith(('application/json', 'text/html')) else 'max-age=3600')
            self.end_headers()
            self.wfile.write(body)

        def jpeg(self, img, q=90):
            self.send(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(), 'image/jpeg')

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == '/':
                    self.send(PAGE.encode(), 'text/html; charset=utf-8')
                elif u.path == '/api/tracks':
                    self.send(json.dumps({'states': STATES, 'tracks': store.summary()}).encode(), 'application/json')
                elif u.path == '/api/frames':
                    self.send(store.frame_meta, 'application/json')
                elif u.path == '/api/manual':
                    self.send(json.dumps({'tracks': store.manual(), 'rejected': store.rejected()}).encode(), 'application/json')
                elif u.path == '/crop':
                    self.jpeg(store.crop(int(q['t']), int(q['i']), int(q.get('px', 128))))
                elif u.path == '/frame':
                    self.jpeg(store.frame(int(q['t']), int(q['i'])), 85)
                elif u.path == '/img':  # a stage-1 frame as recorded
                    self.send((store.recording / store.frames[int(q['k'])]).read_bytes(), 'image/jpeg')
                else:
                    self.send(b'not found', 'text/plain', 404)
            except (KeyError, IndexError, ValueError) as e:
                self.send(f'bad request: {e}'.encode(), 'text/plain', 400)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if path == '/api/label':
                    store.save(int(body['track']), body['segments'])
                elif path == '/api/manual':
                    store.save_manual(body['tracks'])
                elif path == '/api/reject':
                    store.save_rejected(body['ids'])
                else:
                    return self.send(b'not found', 'text/plain', 404)
                self.send(b'{"ok": true}', 'application/json')
            except (KeyError, ValueError, TypeError, AssertionError) as e:
                self.send(json.dumps({'ok': False, 'error': repr(e)}).encode(), 'application/json', 400)

    return Handler


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Traffic-light labels</title>
<style>
:root{--bg:#16181c;--panel:#1f2228;--line:#30343c;--text:#e6e8eb;--dim:#8b919a;--sel:#ffd400;
--red:#e5484d;--yellow:#f5c400;--green:#30a46c;--unlit:#6b7280;--back_or_side:#8b5cf6;--pedestrian:#0ea5e9;
--not_light:#3a3d44;--skip:repeating-linear-gradient(45deg,#555 0 4px,#2a2a2a 4px 8px)}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--text);font:13px/1.4 system-ui,sans-serif;height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:14px;align-items:center;padding:8px 12px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header b{font-size:14px}select,button{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:4px;padding:3px 6px;font:inherit}
.tabs button{cursor:pointer}.tabs button.on{background:#2b3240;border-color:#4b5a75}
.legend{display:flex;gap:10px;flex-wrap:wrap}.legend span{display:inline-flex;gap:4px;align-items:center}
.sw{width:12px;height:12px;border-radius:2px;display:inline-block}kbd{background:#2b2f36;border:1px solid var(--line);border-radius:3px;padding:0 4px;font-size:11px}
main{flex:1;display:flex;min-height:0}.mode{flex:1;display:flex;min-height:0;min-width:0}
.list{width:250px;flex-shrink:0;overflow-y:auto;border-right:1px solid var(--line)}
.item{padding:5px 10px;cursor:pointer;border-bottom:1px solid #23262c}.item:hover{background:#23262c}.item.cur{background:#2b3240}
.item .row{display:flex;justify-content:space-between;gap:8px;color:var(--dim)}.item .row b{color:var(--text);font-weight:600}
.mhead{padding:6px 10px;color:var(--dim);border-bottom:1px solid var(--line)}
.unsure{color:var(--sel)}.mini{display:flex;height:6px;margin-top:3px;border-radius:2px;overflow:hidden}.mini.sugg{opacity:.35}
#work,#fwork{flex:1;display:flex;flex-direction:column;min-width:0}
#info,#finfo{padding:8px 12px;display:flex;gap:16px;align-items:center;border-bottom:1px solid var(--line);flex-wrap:wrap}
#status{margin-left:auto;color:var(--dim)}#status.dirty{color:var(--sel)}#status.saved{color:var(--green)}
#fmsg{margin-left:auto;color:var(--sel)}
#timeline{display:flex;height:14px;margin:8px 12px 0;border-radius:3px;overflow:hidden}
#strip{flex:1;overflow-y:auto;padding:10px 12px;display:flex;flex-wrap:wrap;gap:6px;align-content:flex-start}
.tile{width:116px;cursor:pointer;border:2px solid transparent;border-radius:4px;background:#000;position:relative}
.tile img{width:112px;height:112px;display:block}.tile .bar{height:7px}.tile .no{font-size:10px;color:var(--dim);padding:1px 3px;background:var(--panel)}
.tile.sel{border-color:var(--sel)}
#preview{width:min(540px,40vw);flex-shrink:0;border-left:1px solid var(--line);padding:10px;display:flex;flex-direction:column;gap:6px;overflow-y:auto}
#preview img{width:100%;border-radius:3px;background:#000;min-height:200px}#pcap{color:var(--dim)}
#fslider{margin:8px 12px 0;width:calc(100% - 24px)}
#fwrap{flex:1;overflow:auto;padding:8px 12px}#fcanvas{display:block;cursor:crosshair;border-radius:3px}
.help{color:var(--dim);font-size:12px;line-height:1.7}#fwork .help{padding:6px 12px 10px;border-top:1px solid var(--line)}
</style></head><body>
<header><b>Traffic-light labels</b>
<span class="tabs"><button id="tabT">Tracks <kbd>T</kbd></button> <button id="tabF">Missed lights <kbd>F</kbd></button></span>
<span id="prog"></span>
<span class="tonly"><label>Show <select id="filter"><option value="all">all tracks</option><option value="todo">unlabelled</option><option value="unsure">unlabelled, model unsure</option><option value="done">labelled</option></select></label>
<label>Crops <select id="step"><option value="auto">~72 per track</option><option value="1">every frame</option><option value="2">every 2nd</option><option value="4">every 4th</option></select></label></span>
<span class="fonly" hidden><label>Zoom <select id="zoom"><option value="fit">fit</option><option value="1">1×</option><option value="2">2×</option><option value="3">3×</option></select></label>
<label>View <select id="fview"><option value="top">top strip</option><option value="full">full frame</option></select></label>
<label>Hints <select id="hthr"><option value="9">off</option><option value="0.08">all</option><option value="0.15">conf ≥ 0.15</option><option value="0.3" selected>conf ≥ 0.3</option><option value="0.5">conf ≥ 0.5</option></select></label>
<label>Model lights <select id="mshow"><option value="1">show</option><option value="0">hide</option></select></label></span>
<div class="legend" id="legend"></div></header>
<main>
<section class="mode" id="modeT"><div class="list" id="list"></div>
<div id="work"><div id="info"><span id="title">loading…</span><span id="status"></span></div>
<div id="timeline"></div><div id="strip"></div></div>
<div id="preview"><img id="pimg" alt=""><div id="pcap">hover a crop to see the whole frame</div>
<div class="help"><kbd>1</kbd> red <kbd>2</kbd> yellow <kbd>3</kbd> green <kbd>4</kbd> unlit <kbd>5</kbd> back/side <kbd>6</kbd> pedestrian <kbd>7</kbd> not a light <kbd>0</kbd> skip (unsure)<br>
click a crop = select, <kbd>shift</kbd>+click = range, no selection = whole track<br>
<kbd>Enter</kbd> save &amp; next unlabelled · <kbd>z</kbd> undo · <kbd>Esc</kbd> clear selection · <kbd>a</kbd> select all · <kbd>↑</kbd><kbd>↓</kbd> / <kbd>k</kbd><kbd>j</kbd> previous / next track<br>
<kbd>f</kbd> open the hovered frame in Missed lights (to draw a light the teachers missed)<br>
faded bars in the list are guesses (model, or stage 2 where the model has none; not saved); solid bars are your saved labels.
'model 85%' = how strongly the frames back the model's guess; <span class="unsure">yellow</span> = under 60%, check closely.</div></div></section>
<section class="mode" id="modeF" hidden><div class="list" id="mlist"></div>
<div id="fwork"><div id="finfo"><span id="ftitle"></span><span id="fmsg"></span></div>
<input type="range" id="fslider" min="0" value="0"><div id="fwrap"><canvas id="fcanvas"></canvas></div>
<div class="help">drag on the image = draw a box (a new light, or a keyframe of the selected light) · click a dashed hint = use that box · click a drawn box = select it · double-click a tracked box = open its track<br>
<kbd>1</kbd>–<kbd>7</kbd> <kbd>0</kbd> state of the selected light from this frame on · <kbd>shift</kbd>+key = the whole light · boxes between keyframes are interpolated: draw again wherever the box drifts<br>
<kbd>←</kbd><kbd>→</kbd> / <kbd>a</kbd><kbd>d</kbd> frame (<kbd>shift</kbd> = 10) · <kbd>h</kbd> / <kbd>shift</kbd>+<kbd>h</kbd> next / previous frame with an open hint · <kbd>Del</kbd> delete this keyframe, <kbd>shift</kbd>+<kbd>Del</kbd> the whole light · <kbd>Esc</kbd>/<kbd>n</kbd> deselect · <kbd>z</kbd> undo · <kbd>t</kbd> back to tracks<br>
coloured dashed 'model' box = a light the model found that no track covers: click = accept it as a drawn light (then check its states) · <kbd>x</kbd> reject it (the one under the mouse) · <kbd>p</kbd> / <kbd>shift</kbd>+<kbd>p</kbd> next / previous model light<br>
solid boxes = tracked lights (dashed = stage-2 guess not yet labelled) · thick = drawn by you (◆ = keyframe, white outline = selected) · grey dashed = teacher boxes no track kept</div></div></section>
</main>
<script>
const KEYS={'1':'red','2':'yellow','3':'green','4':'unlit','5':'back_or_side','6':'pedestrian','7':'not_light','0':'skip'};
const NAMES={red:'red',yellow:'yellow',green:'green',unlit:'unlit',back_or_side:'back / side',pedestrian:'pedestrian',not_light:'not a light',skip:'skip (unsure)'};
const COL={red:'#ff4d55',yellow:'#ffd000',green:'#2fd27a',unlit:'#a3acb7',back_or_side:'#a78bfa',pedestrian:'#38bdf8',not_light:'#ffffff',skip:'#ff9ecf'};
let mode='T',tracks=[],byId={},cur=null,states=[],idx=[],sel=null,anchor=null,dirty=false,undo=[],pv=0;
const $=id=>document.getElementById(id);
const col=s=>`var(--${s})`;
function fmt(s){const m=Math.floor(s/60);return `${m}:${String(Math.floor(s%60)).padStart(2,'0')}`}
function segBar(el,segs,n){el.innerHTML='';for(const s of segs){const d=document.createElement('div');d.style.flex=(s.to-s.from+1)/n;d.style.background=col(s.state);d.title=NAMES[s.state];el.appendChild(d)}}
function runs(a){const o=[];let st=0;for(let i=1;i<=a.length;i++)if(i==a.length||a[i]!=a[st]){o.push({from:st,to:i-1,state:a[st]});st=i}return o}
function expand(segs,n){const a=new Array(n);for(const s of segs)for(let i=s.from;i<=s.to;i++)a[i]=s.state;return a}

/* ---------------- tracks mode ---------------- */
function unsure(t){return !t.label&&t.src=='model'&&t.agree<0.6}
function passes(t,f){return f=='all'||(f=='todo'?!t.label:f=='unsure'?unsure(t):!!t.label)}
function visible(){const f=$('filter').value;return tracks.filter(t=>passes(t,f))}
function guessTag(t){return t.label?'':t.src=='model'?`<span class="${t.agree<0.6?'unsure':''}">model ${Math.round(t.agree*100)}%</span>`:'stage-2 guess'}
function renderList(){const L=$('list');L.innerHTML='';for(const t of visible()){const d=document.createElement('div');d.className='item'+(cur&&t.id==cur.id?' cur':'');d.dataset.id=t.id;
d.innerHTML=`<div class="row"><b>#${t.id}</b><span>${fmt(t.start_s)} · ${t.n} fr · ${t.box_h}px</span></div>${t.label?'':`<div class="row"><span>${guessTag(t)}</span></div>`}<div class="mini${t.label?'':' sugg'}"></div>`;
segBar(d.querySelector('.mini'),t.label||t.suggest,t.n);d.onclick=()=>open(t.id);L.appendChild(d)}
const done=tracks.filter(t=>t.label).length;$('prog').textContent=`${done} / ${tracks.length} tracks labelled · ${manual.length} drawn`}
async function open(id){if(cur&&dirty)await save(false);cur=byId[id];states=expand(cur.label||cur.suggest,cur.n);sel=null;anchor=null;dirty=false;undo=[];
const st=$('step').value=='auto'?Math.max(1,Math.ceil(cur.n/72)):+$('step').value;idx=[];for(let i=0;i<cur.n;i+=st)idx.push(i);
$('title').innerHTML=`<b>Track #${cur.id}</b> · starts ${fmt(cur.start_s)} · ${cur.n} frames · box ~${cur.box_h}px tall · crop every ${st} frame${st>1?'s':''}`;
const S=$('strip');S.innerHTML='';idx.forEach((fi,k)=>{const d=document.createElement('div');d.className='tile';d.dataset.k=k;
d.innerHTML=`<img loading="lazy" src="/crop?t=${cur.id}&i=${fi}&px=112"><div class="bar"></div><div class="no">frame ${fi}</div>`;
d.onclick=e=>clickTile(k,e.shiftKey);d.onmouseenter=()=>preview(fi);S.appendChild(d)});
preview(idx[Math.floor(idx.length/2)]);paint();renderList();const it=document.querySelector(`.item[data-id="${id}"]`);if(it)it.scrollIntoView({block:'nearest'})}
function caption(){$('pcap').textContent=`frame ${pv} of ${cur.n} · ${NAMES[states[pv]]}`}
function preview(fi){pv=fi;$('pimg').src=`/frame?t=${cur.id}&i=${fi}`;caption()}
function paint(){caption();document.querySelectorAll('.tile').forEach(d=>{const k=+d.dataset.k;d.querySelector('.bar').style.background=col(states[idx[k]]);
d.classList.toggle('sel',!!sel&&k>=sel.a&&k<=sel.b)});segBar($('timeline'),runs(states),cur.n);
const s=$('status');s.className=dirty?'dirty':cur.label?'saved':'';s.textContent=dirty?'edited, not saved (Enter)':cur.label?'saved':cur.src=='model'?`model guess (${Math.round(cur.agree*100)}% agreement), not saved (Enter accepts)`:'stage-2 guess, not saved (Enter accepts)'}
function clickTile(k,shift){if(shift&&anchor!==null)sel={a:Math.min(anchor,k),b:Math.max(anchor,k)};else{sel={a:k,b:k};anchor=k}paint()}
function assign(state){undo.push(states.slice());let a=0,b=cur.n-1;if(sel){a=idx[sel.a];b=sel.b+1<idx.length?idx[sel.b+1]-1:cur.n-1}
for(let i=a;i<=b;i++)states[i]=state;dirty=true;paint()}
async function save(next){const segs=runs(states);const r=await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({track:cur.id,segments:segs})});
if(!r.ok){alert('save failed: '+await r.text());return}cur.label=segs;dirty=false;
if(next){const i=tracks.indexOf(cur),f=$('filter').value=='unsure'?'unsure':'todo',ok=t=>passes(t,f);
const nx=tracks.slice(i+1).find(ok)||tracks.find(ok)||tracks.slice(i+1).find(t=>!t.label)||tracks.find(t=>!t.label);if(nx)open(nx.id);else{renderList();paint();alert('all tracks labelled')}}else{renderList();paint()}}
function move(d){const v=visible();if(!v.length)return;let i=v.indexOf(cur);i=i<0?0:Math.min(Math.max(i+d,0),v.length-1);open(v[i].id)}
function keyT(e){if(!cur)return;
if(KEYS[e.key]){assign(KEYS[e.key]);e.preventDefault()}else if(e.key=='Enter'){save(true);e.preventDefault()}
else if(e.key=='z'&&undo.length){states=undo.pop();dirty=true;paint()}else if(e.key=='Escape'){sel=null;anchor=null;paint()}
else if(e.key=='a'){sel={a:0,b:idx.length-1};anchor=0;paint()}else if(e.key=='ArrowDown'||e.key=='j'){move(1);e.preventDefault()}else if(e.key=='ArrowUp'||e.key=='k'){move(-1);e.preventDefault()}
else if(e.key=='f'||e.key=='F'){setMode('F');goto(cur.k0+pv)}}

/* ---------------- missed-lights mode ---------------- */
let FM=null,fk=0,manual=[],msel=null,mundo=[],drag=null,rejected=new Set(),mouse=null;const icache=new Map();
function ftime(k){return parseInt(FM.files[k].split('/').pop())/30}
function img(k){if(!icache.has(k)){const im=new Image();im.onload=()=>{if(k==fk&&mode=='F')drawFrame()};im.src='/img?k='+k;icache.set(k,im);if(icache.size>40)icache.delete(icache.keys().next().value)}return icache.get(k)}
function keyIdx(t,k){return t.keys.findIndex(x=>x.k==k)}
function boxAt(t,k){const K=t.keys;if(!K.length||k<K[0].k||k>K[K.length-1].k)return null;let j=0;while(j+1<K.length&&K[j+1].k<=k)j++;const a=K[j];
if(a.k==k)return{box:a.box.slice(),state:a.state,key:true};const b=K[j+1],u=(k-a.k)/(b.k-a.k);return{box:a.box.map((v,i)=>v+(b.box[i]-v)*u),state:a.state,key:false}}
function iou(a,b){const w=Math.min(a[2],b[2])-Math.max(a[0],b[0]),h=Math.min(a[3],b[3])-Math.max(a[1],b[1]);if(w<=0||h<=0)return 0;const i=w*h;return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)}
function mboxes(k){const o=[];for(const t of manual){const r=boxAt(t,k);if(r)o.push({t,...r})}return o}
function propOpen(p){if(rejected.has(p.id))return false;  // accepted = a drawn light covers it on a keyframe
return !p.keys.some(x=>mboxes(x.k).some(m=>iou(m.box,x.box)>=0.3))}
function openProps(k){if($('mshow').value=='0')return[];const o=[];for(const p of FM.props){const K=p.keys;if(k<K[0].k||k>K[K.length-1].k||!propOpen(p))continue;const r=boxAt(p,k);if(r)o.push({p,...r})}return o}
function openHints(k){const thr=+$('hthr').value;if(!FM.hints[k].some(h=>h[4]>=thr))return[];const mb=mboxes(k),pb=openProps(k);
return FM.hints[k].filter(h=>h[4]>=thr&&!mb.some(m=>iou(m.box,h)>=0.3)&&!pb.some(m=>iou(m.box,h)>=0.3))}
function trackState(id,i){const t=byId[id];for(const s of (t.label||t.suggest))if(i>=s.from&&i<=s.to)return s.state;return 'skip'}
function fscale(){const z=$('zoom').value;return z=='fit'?Math.max(0.3,($('fwrap').clientWidth-24)/1024):+z}
function rect(g,b,s,c,w,dash){g.save();g.strokeStyle=c;g.lineWidth=w;g.setLineDash(dash||[]);g.strokeRect(b[0]*s-1.5,b[1]*s-1.5,(b[2]-b[0])*s+3,(b[3]-b[1])*s+3);g.restore()}
function text(g,b,s,c,t){g.save();g.font='11px system-ui';g.lineWidth=3;g.strokeStyle='#000';g.fillStyle=c;const y=Math.max(b[1]*s-4,10);g.strokeText(t,b[0]*s,y);g.fillText(t,b[0]*s,y);g.restore()}
function norm(d){return[Math.min(d.x,d.x2),Math.min(d.y,d.y2),Math.max(d.x,d.x2),Math.max(d.y,d.y2)]}
function msg(t){$('fmsg').textContent=t||''}
function drawFrame(){if(!FM)return;const c=$('fcanvas'),g=c.getContext('2d'),s=fscale(),H=$('fview').value=='top'?480:768;
c.width=Math.round(1024*s);c.height=Math.round(H*s);g.imageSmoothingEnabled=s<1.5;g.fillStyle='#000';g.fillRect(0,0,c.width,c.height);
const im=img(fk);if(im.complete&&im.naturalWidth)g.drawImage(im,0,0,1024,H,0,0,1024*s,H*s);
for(const [id,i,b] of FM.tracks[fk]){const st=trackState(id,i),lab=!!byId[id].label;rect(g,b,s,COL[st],lab?2:1,lab?[]:[4,2]);text(g,b,s,COL[st],'#'+id)}
for(const h of openHints(fk)){rect(g,h,s,'#d0d0d0',1,[2,3]);text(g,h,s,'#d0d0d0',h[4].toFixed(2))}
for(const m of openProps(fk)){rect(g,m.box,s,COL[m.state],2,[6,3]);text(g,m.box,s,COL[m.state],`model ${m.p.conf.toFixed(2)} ${NAMES[m.state]}`)}
for(const m of mboxes(fk)){const on=m.t.id==msel;if(on)rect(g,[m.box[0]-3/s,m.box[1]-3/s,m.box[2]+3/s,m.box[3]+3/s],s,'#fff',1,[4,3]);rect(g,m.box,s,COL[m.state],3,[]);text(g,m.box,s,COL[m.state],(m.key?'◆ ':'')+NAMES[m.state])}
if(drag&&drag.moved)rect(g,norm(drag),s,'#fff',1,[]);
const t=manual.find(t=>t.id==msel);
$('ftitle').innerHTML=`<b>frame ${fk+1} / ${FM.files.length}</b> · ${fmt(ftime(fk))} · ${FM.tracks[fk].length} tracked · ${openHints(fk).length} open hints · ${openProps(fk).length} model lights · `+(t?`selected light: ${t.keys.length} keyframe${t.keys.length>1?'s':''}`:'nothing selected (drawing starts a new light)')}
function renderMList(){const L=$('mlist');L.innerHTML=`<div class="mhead">${manual.length} drawn light${manual.length==1?'':'s'} · click to jump</div>`;
for(const t of [...manual].sort((a,b)=>a.keys[0].k-b.keys[0].k)){const k0=t.keys[0].k,k1=t.keys[t.keys.length-1].k;
const sts=t.keys.map(x=>x.state).filter((s,i,a)=>i==0||s!=a[i-1]).map(s=>`<span style="color:${COL[s]}">${NAMES[s]}</span>`).join(' → ');
const d=document.createElement('div');d.className='item'+(t.id==msel?' cur':'');
d.innerHTML=`<div class="row"><b>${fmt(ftime(k0))}</b><span>${k1-k0+1} fr · ${t.keys.length} key${t.keys.length>1?'s':''}</span></div><div class="row"><span>${sts}</span></div>`;
d.onclick=()=>{msel=t.id;goto(fk>=k0&&fk<=k1?fk:k0)};L.appendChild(d)}
const P=FM.props.filter(propOpen);const h=document.createElement('div');h.className='mhead';h.textContent=`${P.length} model lights to check · click to jump`;L.appendChild(h);
for(const p of P){const k0=p.keys[0].k,st=p.keys[0].state,d=document.createElement('div');d.className='item';
d.innerHTML=`<div class="row"><b>${fmt(ftime(k0))}</b><span>${p.n} fr · conf ${p.conf.toFixed(2)}</span></div><div class="row"><span style="color:${COL[st]}">model: ${NAMES[st]}</span></div>`;
d.onclick=()=>{msel=null;goto(k0)};L.appendChild(d)}
if(tracks.length)$('prog').textContent=`${tracks.filter(t=>t.label).length} / ${tracks.length} tracks labelled · ${manual.length} drawn · ${P.length} model lights open`}
function goto(k){fk=Math.max(0,Math.min(FM.files.length-1,k));for(let j=1;j<=3;j++)if(fk+j<FM.files.length)img(fk+j);$('fslider').value=fk;msg('');renderMList();drawFrame()}
function pushU(){mundo.push(JSON.stringify({manual,rejected:[...rejected]}));if(mundo.length>200)mundo.shift()}
async function saveRejected(){const r=await fetch('/api/reject',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:[...rejected]})});if(!r.ok)alert('save failed: '+await r.text())}
function acceptProp(p){pushU();const t={id:'m'+Date.now().toString(36),keys:p.keys.map(x=>({k:x.k,file:x.file,box:x.box.slice(),state:x.state}))};manual.push(t);msel=t.id;saveManual();
msg(`accepted the model light (${t.keys.length} keyframes): check its state (1–7 from a frame on, shift = whole light) and redraw where the box drifts`)}
function rejectProp(){const P=openProps(fk);if(!P.length){msg('no model light on this frame');return}
let m=P.length==1?P[0]:mouse&&P.find(o=>mouse[0]>=o.box[0]-4&&mouse[0]<=o.box[2]+4&&mouse[1]>=o.box[1]-4&&mouse[1]<=o.box[3]+4);
if(!m){msg('several model lights here: put the mouse on the one to reject');return}pushU();rejected.add(m.p.id);saveRejected();renderMList();drawFrame();msg('rejected (z undoes)')}
function nextProp(dir){const P=FM.props.filter(propOpen).map(p=>p.keys[0].k);const c=dir>0?P.filter(k=>k>fk):P.filter(k=>k<fk);
if(!c.length){msg('no more model lights that way');return}msel=null;goto(dir>0?Math.min(...c):Math.max(...c))}
async function saveManual(){renderMList();drawFrame();
const r=await fetch('/api/manual',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tracks:manual.map(t=>({id:t.id,keys:t.keys.map(x=>({file:x.file,box:x.box,state:x.state}))}))})});
if(!r.ok)alert('save failed: '+await r.text())}
function r1(b){return b.map(v=>Math.round(v*10)/10)}
function setBox(b){b=r1(b);pushU();let t=manual.find(t=>t.id==msel);
if(!t){t={id:'m'+Date.now().toString(36),keys:[{k:fk,file:FM.files[fk],box:b,state:'skip'}]};manual.push(t);msel=t.id;saveManual();msg('new light: press 1–7 for its state');return}
const j=keyIdx(t,fk);if(j>=0)t.keys[j].box=b;else{const r=boxAt(t,fk);const st=r?r.state:(fk<t.keys[0].k?t.keys[0].state:t.keys[t.keys.length-1].state);
t.keys.push({k:fk,file:FM.files[fk],box:b,state:st});t.keys.sort((a,c)=>a.k-c.k)}saveManual()}
function setState(st,whole){const t=manual.find(t=>t.id==msel);if(!t){msg('select a drawn box (click it) or draw one first');return}
if(whole){pushU();t.keys.forEach(x=>x.state=st);return saveManual()}
const j=keyIdx(t,fk);if(j>=0){pushU();t.keys[j].state=st;return saveManual()}
const r=boxAt(t,fk);if(!r){msg('the selected light has no box on this frame: draw it first');return}
pushU();t.keys.push({k:fk,file:FM.files[fk],box:r1(r.box),state:st});t.keys.sort((a,c)=>a.k-c.k);saveManual()}
function delKey(whole){const t=manual.find(t=>t.id==msel);if(!t){msg('nothing selected');return}
if(whole){if(!confirm(`Delete this drawn light (${t.keys.length} keyframes)?`))return;pushU();manual=manual.filter(x=>x!==t);msel=null;return saveManual()}
const j=keyIdx(t,fk);if(j<0){msg('the selected light has no keyframe on this frame');return}
pushU();t.keys.splice(j,1);if(!t.keys.length){manual=manual.filter(x=>x!==t);msel=null}saveManual()}
function undoM(){if(!mundo.length)return;const u=JSON.parse(mundo.pop());manual=u.manual;const rj=new Set(u.rejected);
const rch=rj.size!=rejected.size||[...rj].some(i=>!rejected.has(i));rejected=rj;if(rch)saveRejected();if(!manual.some(t=>t.id==msel))msel=null;saveManual()}
function nextHint(dir){for(let k=fk+dir;k>=0&&k<FM.files.length;k+=dir)if(openHints(k).length){goto(k);return}msg('no more frames with open hints that way')}
function hitTest(x,y){const m=4/fscale(),inside=b=>x>=b[0]-m&&x<=b[2]+m&&y>=b[1]-m&&y<=b[3]+m;
const mb=mboxes(fk).find(o=>inside(o.box));if(mb)return{kind:'manual',t:mb.t};
const pr=openProps(fk).find(o=>inside(o.box));if(pr)return{kind:'prop',p:pr.p};
const h=openHints(fk).find(inside);if(h)return{kind:'hint',box:h.slice(0,4)};
const tb=FM.tracks[fk].find(o=>inside(o[2]));if(tb)return{kind:'track',id:tb[0],i:tb[1]};return null}
function pt(e){const r=$('fcanvas').getBoundingClientRect(),s=fscale();return[(e.clientX-r.left)/s,(e.clientY-r.top)/s]}
$('fcanvas').addEventListener('mousedown',e=>{if(e.button)return;const p=pt(e);drag={x:p[0],y:p[1],x2:p[0],y2:p[1],moved:false};e.preventDefault()});
$('fcanvas').addEventListener('mousemove',e=>{mouse=pt(e)});
window.addEventListener('mousemove',e=>{if(!drag)return;const p=pt(e),s=fscale();drag.x2=Math.max(0,Math.min(1024,p[0]));drag.y2=Math.max(0,Math.min(768,p[1]));
if(Math.abs(drag.x2-drag.x)*s>4||Math.abs(drag.y2-drag.y)*s>4)drag.moved=true;if(drag.moved)drawFrame()});
window.addEventListener('mouseup',()=>{if(!drag)return;const d=drag;drag=null;
if(d.moved){const b=norm(d);if(b[2]-b[0]>=2&&b[3]-b[1]>=2)setBox(b);else drawFrame();return}
const h=hitTest(d.x,d.y);if(!h){msel=null;renderMList();drawFrame()}else if(h.kind=='manual'){msel=h.t.id;renderMList();drawFrame()}
else if(h.kind=='hint')setBox(h.box);else if(h.kind=='prop')acceptProp(h.p);else msg(`#${h.id} is a tracked light: label it in Tracks (double-click opens it)`)});
$('fcanvas').addEventListener('dblclick',e=>{const p=pt(e),h=hitTest(p[0],p[1]);if(h&&h.kind=='track'){setMode('T');open(h.id).then(()=>preview(h.i))}});
function keyF(e){if(!FM)return;const d=/^(Digit|Numpad)(\d)$/.exec(e.code);
if(d&&KEYS[d[2]]){setState(KEYS[d[2]],e.shiftKey);e.preventDefault();return}
switch(e.key){case 'ArrowRight':case 'd':case 'D':goto(fk+(e.shiftKey?10:1));break;case 'ArrowLeft':case 'a':case 'A':goto(fk-(e.shiftKey?10:1));break;
case 'h':nextHint(1);break;case 'H':nextHint(-1);break;case 'p':nextProp(1);break;case 'P':nextProp(-1);break;case 'x':rejectProp();break;case 'Delete':case 'Backspace':delKey(e.shiftKey);break;
case 'Escape':case 'n':msel=null;renderMList();drawFrame();break;case 'z':undoM();break;case 't':case 'T':setMode('T');break;default:return}
e.preventDefault()}

/* ---------------- shared ---------------- */
function setMode(m){mode=m;$('modeT').hidden=m!='T';$('modeF').hidden=m!='F';document.querySelectorAll('.tonly').forEach(x=>x.hidden=m!='T');
document.querySelectorAll('.fonly').forEach(x=>x.hidden=m!='F');$('tabT').classList.toggle('on',m=='T');$('tabF').classList.toggle('on',m=='F');if(m=='F'){renderMList();drawFrame()}}
document.addEventListener('keydown',e=>{if(['SELECT','INPUT'].includes(e.target.tagName)||e.ctrlKey||e.metaKey||e.altKey)return;
if(mode=='T'){if((e.key=='f'||e.key=='F')&&!cur){setMode('F');return}keyT(e)}else keyF(e)});
$('tabT').onclick=()=>setMode('T');$('tabF').onclick=()=>setMode('F');
$('filter').onchange=renderList;$('step').onchange=()=>cur&&open(cur.id);
for(const id of ['zoom','fview','hthr','mshow'])$(id).onchange=()=>{$(id).blur();renderMList();drawFrame()};
$('fslider').oninput=()=>goto(+$('fslider').value);$('fslider').onchange=()=>$('fslider').blur();
window.addEventListener('resize',()=>mode=='F'&&drawFrame());
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
(async()=>{const [a,b,c]=await Promise.all(['/api/tracks','/api/frames','/api/manual'].map(u=>fetch(u).then(r=>r.json())));
tracks=a.tracks;tracks.forEach(t=>byId[t.id]=t);FM=b;manual=c.tracks;rejected=new Set(c.rejected||[]);$('fslider').max=FM.files.length-1;
$('legend').innerHTML=Object.entries(KEYS).sort((x,y)=>(x[0]=='0')-(y[0]=='0')||x[0]-y[0]).map(([k,s])=>`<span><kbd>${k}</kbd><i class="sw" style="background:${col(s)}"></i>${NAMES[s]}</span>`).join('');
setMode('T');const first=tracks.find(t=>!t.label)||tracks[0];if(first)open(first.id);else $('title').textContent='no tracks in tracks.json'})();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    store = Store(args.dataset, args.recording)
    n_done = sum(store.matches(int(k), v) for k, v in store.labels.items())
    print(f'{len(store.tracks)} tracks, {n_done} labelled, {len(store.manual())} drawn lights; labels -> {store.path}, '
          f'{store.boxes_path}\nopen http://localhost:{args.port}', flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(store)).serve_forever()


if __name__ == '__main__':
    main()
