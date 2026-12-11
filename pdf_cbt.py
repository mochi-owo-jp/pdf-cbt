#!/usr/bin/env python3
"""pdf_cbt.py - 問題PDF+解答PDF から CBT模試用データ (問題画像+questions.json) を作る汎用ツール

使い方:
  python3 pdf_cbt.py --qs 問題.pdf --ans 解答.pdf --out 出力dir --title "試験名" \
      [--questions 80] [--minutes 150] [--pass-score 60] [--source "出典表記"] \
      [--field-names '{"Ｔ":"テクノロジ系","Ｍ":"マネジメント系","Ｓ":"ストラテジ系"}'] \
      [--dpi 200] [--keep-pages]

方式:
  1. 問題PDFをページ画像化 (PDFium優先、無ければ pdftoppm)
  2. 問題の開始位置を検出
     a. テキスト層があるPDF: pdftotext -bbox の単語座標から「問N」を検出（正確）
     b. pdftotextで取れないPDF (日本語フォント未埋め込み等): PDFiumの文字座標から検出
     c. 画像のみのPDF: tesseract OCR (jpn) で左マージンの「問N」を検出（要 tesseract）
  3. 次の問題の開始位置までを切り出し、ページ跨ぎは縦に連結、余白はインク検出でトリム
  4. 解答PDFから正解を抽出 (pdftotext -layout、取れなければPDFiumの文字抽出。分野は任意)
  5. QAレポート (report.json) を出力: 検出数、欠落、大きな空白、選択肢の有無など

解説付きPDFにも対応 (形式は自動判定。--ans は省略可):
- 交互型: 問題ヘッダ「(N)」と【答え】/【解説】解説が交互に載るタイプ。
  正解は解説文中の「正解は②」等から抽出する
- 別冊型: 前半に問題、後半「解答・解説」に「問N 正解 X」+解説が連番で並ぶタイプ
- 別ファイル型: 解答PDF側に「(N) ─ 解答 X」+解説が問ごとに並ぶタイプ
- 教科書型: 章ごとに番号が振り直される問題集。「N ★」/「N ○/×」ヘッダの
  章ブロック型と、問題ページと「解説」見出し+「正解 N」の解説ページが交互に
  載るサイドバー付きレイアウト。番号は通し番号に振り直す
  (交互型・別冊型の章ごと振り直しも同様)
解答表は IPA式/宅建式/大問小問式/共通テスト式 (解答記号→数字) を自動判別する。
問題画像と解説画像 (images/eNN.jpg) を分けて切り出し、
questions.json に exp / choices が付く。

依存: Pillow, numpy。描画・文字抽出は pypdfium2 (pip) か poppler-utils
(pdftoppm/pdftotext) のどちらか。日本語フォント未埋め込みPDF (宅建・共通テスト等) は
popplerのCMapパックが無い環境では日本語が消えるため pypdfium2 推奨。
OCRモードのみ tesseract-ocr-jpn (無ければ rapidocr-onnxruntime)。
問題データの権利は元の試験実施団体にあります。生成物は個人学習用に留めてください。
"""
import argparse, csv, io, json, os, re, subprocess, sys
import numpy as np
from PIL import Image

FW = str.maketrans('０１２３４５６７８９', '0123456789')
HEADER_RE = re.compile(r'^問([0-9０-９]{1,3})$')
# OCRでは「問」が誤読されることがある (既存APパイプラインの知見)
OCR_GLYPH = r'[問間門聞閃]'
# 「問N」「【問N】」(宅建)「第N問」(共通テスト大問)
OCR_FULL = re.compile(rf'^(?:【?{OCR_GLYPH}[0-9０-９]{{0,3}}】?|第[0-9０-９]{{1,2}}{OCR_GLYPH})$')
OCR_MERGED = re.compile(rf'^(?:【?{OCR_GLYPH}[0-9０-９]{{1,3}}(?=[^0-9０-９])|第[0-9０-９]{{1,2}}{OCR_GLYPH})')


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{r.stderr[:500]}")
    return r.stdout


def render_pages(pdf, work_dir, dpi):
    """ページ画像化。PDFium優先 (フォント未埋め込みPDFでも日本語が描画できる)、
    pypdfium2 が無ければ pdftoppm。戻り値: (pngパスリスト, バックエンド名)"""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        run(['pdftoppm', '-png', '-r', str(dpi), pdf, os.path.join(work_dir, 'page')])
        pngs = sorted(os.path.join(work_dir, f) for f in os.listdir(work_dir)
                      if f.endswith('.png'))
        return pngs, 'pdftoppm'
    doc = pdfium.PdfDocument(pdf)
    width = max(2, len(str(len(doc))))
    pngs = []
    for i, page in enumerate(doc, 1):
        img = page.render(scale=dpi / 72).to_pil().convert('L')
        path = os.path.join(work_dir, f'page-{i:0{width}d}.png')
        img.save(path)
        pngs.append(path)
    return pngs, 'pdfium'


def pdfium_lines(pdf):
    """PDFiumの文字座標から行を復元する。pypdfium2 が無ければ None。
    戻り値: [{page,pw,y,x,text,spaced,chars}] (y,xはpt、原点は左上。
    text=文字をそのまま連結、spaced=大きな字間隔に空白を入れたもの)"""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    doc = pdfium.PdfDocument(pdf)
    lines = []
    for pno, page in enumerate(doc, 1):
        pw, ph = page.get_size()
        # 文字座標は mediabox 基準。描画 (cropbox) 基準に直す
        # (cropbox がずれた教材PDFでは、そのままだと切り出しがずれる)
        crop_left, crop_bottom, _crop_right, _crop_top = page.get_cropbox()
        tp = page.get_textpage()
        chars = []
        for i in range(tp.count_chars()):
            ch = tp.get_text_range(i, 1)
            if not ch or ch in '\r\n':
                continue
            left, bottom, right, top = tp.get_charbox(i)  # pt、原点は左下
            chars.append({'ch': ch, 'x': left - crop_left,
                          'x2': right - crop_left, 'y': ph - top + crop_bottom})
        chars.sort(key=lambda c: (c['y'], c['x']))
        page_lines = []
        for c in chars:
            for ln in page_lines[-3:]:
                if abs(ln['y'] - c['y']) < 3:
                    ln['chars'].append(c)
                    break
            else:
                page_lines.append({'page': pno, 'pw': pw, 'y': c['y'], 'chars': [c]})
        for ln in page_lines:
            cs = sorted(ln['chars'], key=lambda c: c['x'])
            ln['chars'] = cs
            ln['x'] = cs[0]['x']
            ln['text'] = ''.join(c['ch'] for c in cs)
            spaced = cs[0]['ch']
            for prev, c in zip(cs, cs[1:]):
                if c['x'] - prev['x2'] > 4:
                    spaced += ' '
                spaced += c['ch']
            ln['spaced'] = spaced
            lines.append(ln)
    lines.sort(key=lambda L: (L['page'], L['y']))
    return lines


def pdfium_text(pdf):
    """PDFiumの文字抽出を行テキスト化 (解答抽出用)。無ければ None"""
    lines = pdfium_lines(pdf)
    if lines is None:
        return None
    out, cur = [], 0
    for ln in lines:
        while cur < ln['page']:
            out.append('\f')
            cur += 1
        out.append(ln['spaced'])
    return '\n'.join(out)


def pdfium_words(pdf):
    """PDFiumの文字を字間隔で単語化 (pdftotext -bbox の代替)。無ければ None"""
    lines = pdfium_lines(pdf)
    if lines is None:
        return None
    words = []
    for ln in lines:
        cur = None
        for c in ln['chars']:
            if cur is None or c['x'] - cur['x2'] > 4:
                if cur:
                    words.append(cur)
                cur = {'page': ln['page'], 'pw': ln['pw'], 'x': c['x'],
                       'y': ln['y'], 'x2': c['x2'], 'w': c['ch']}
            else:
                cur['w'] += c['ch']
                cur['x2'] = c['x2']
        if cur:
            words.append(cur)
    return words


def pdftotext_words(pdf):
    """pdftotext -bbox の単語リスト。pdftotext が無い/失敗したら None"""
    try:
        out = run(['pdftotext', '-bbox', pdf, '-'])
    except (RuntimeError, FileNotFoundError):
        return None
    words, page_no, page_w = [], 0, None
    for line in out.splitlines():
        m = re.search(r'<page width="([\d.]+)" height="([\d.]+)"', line)
        if m:
            page_no += 1
            page_w = float(m.group(1))
            continue
        m = re.search(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)"[^>]*>([^<]+)</word>', line)
        if m and page_w:
            words.append({'page': page_no, 'pw': page_w, 'x': float(m.group(1)),
                          'y': float(m.group(2)), 'x2': float(m.group(3)),
                          'w': m.group(4).strip()})
    return words


def parse_answers(ans_pdf):
    """解答PDF -> ({q: {'answer': ..., 'field': ...|None}}, 形式, バックエンド)。
    形式を自動判別する。テキスト抽出は pdftotext 優先、取れなければ PDFium。
    対応: (a) IPA式「問N ア [分野]」 (b) 宅建式「問1 問2 ...」行の次行に正解番号列
          (c) 神奈川高校入試式「問N (ｱ) 4 2点 ...」小問単位 -> answer は小問リスト"""
    try:
        ans, style = _answers_from_text(run(['pdftotext', '-layout', ans_pdf, '-']), ans_pdf)
        if style != 'unknown':
            return ans, style, 'pdftotext'
    except (RuntimeError, FileNotFoundError):
        pass
    txt = pdfium_text(ans_pdf)
    if txt is not None:
        ans, style = _answers_from_text(txt, ans_pdf)
        return ans, style, 'pdfium'
    return {}, 'unknown', 'none'


def _answers_from_text(txt, ans_pdf):
    # (a) IPA式
    pairs = re.findall(r'問\s*(\d{1,3})\s+([アイウエ])(?:\s+([ＴＭＳ]))?', txt)
    if len(pairs) >= 5:
        return {int(n): {'answer': a, 'field': f or None} for n, a, f in pairs}, 'ipa'
    # (c) 大問-小問式: (ｱ)〜(ｵ) 正解 配点。2段組みのため座標で左右に分けて読む
    if re.search(r'\([ｱ-ｵ]\)\s*\d+\s*\d+点', txt):
        raw = pdftotext_words(ans_pdf) or pdfium_words(ans_pdf) or []
        words = [(0 if wd['x'] < wd['pw'] / 2 else 1, wd['y'], wd['x'], wd['w'])
                 for wd in raw]
        # 「問」「1」は別単語で、ラベルはブロック中央に置かれる。
        # 列ごとに小問エントリを y 順に並べ、ｱ から始まる塊を大問として、
        # 同じ列の問ラベル (y順) に対応付ける。
        labels, entries = [], []
        for i, (col, y, x, w) in enumerate(words):
            if w == '問':
                cands = [(x2, w2) for col2, y2, x2, w2 in words
                         if col2 == col and abs(y2 - y) < 3 and 0 < x2 - x < 20
                         and re.fullmatch(r'\d{1,2}', w2)]
                if cands:
                    labels.append((col, y, int(min(cands)[1])))
            sm = re.fullmatch(r'\(([ｱ-ｵ])\)', w)
            if sm:
                cands = [(x2, w2) for col2, y2, x2, w2 in words
                         if col2 == col and abs(y2 - y) < 6 and x2 > x
                         and re.fullmatch(r'\d+', w2)]
                if cands:
                    entries.append((col, y, sm.group(1), min(cands)[1]))
        ans = {}
        for col in (0, 1):
            col_labels = [q for c, _, q in sorted(labels) if c == col]
            col_entries = sorted(e for e in entries if e[0] == col)
            groups = []
            for _, _, sub, a in col_entries:
                if sub == 'ｱ' or not groups:
                    groups.append([])
                groups[-1].append({'sub': sub, 'answer': a})
            for q, g in zip(col_labels, groups):
                ans[q] = {'answer': g, 'field': None}
        return ans, 'daimon-shomon'
    # (d) 共通テスト式: 解答記号 (ア、イ、ウ…) に数字を入れる正解表。
    # 表は左右2段組みで、行ごとに「解答記号列 正解列 配点」。単語座標で
    # 段を分け、解答記号がアから始まる行で次の大問に進む。記号の並びが
    # アイウエオ…の順に連続しない場合は黙ってずらさず未対応にする
    if '解答記号' in txt:
        words = pdftotext_words(ans_pdf) or pdfium_words(ans_pdf) or []
        kana_order = 'アイウエオカキクケコサシスセソタチツテトナニヌネノ' \
                     'ハヒフヘホマミムメモヤユヨラリルレロワヲン'
        labels, rows = [], []
        for wd in words:
            col = 0 if wd['x'] < wd['pw'] / 2 else 1
            lm = re.fullmatch(r'第([0-9０-９]{1,2})問', wd['w'])
            if lm:
                labels.append({'page': wd['page'], 'col': col, 'y': wd['y'],
                               'q': int(lm.group(1).translate(FW))})
                continue
            if re.fullmatch(r'[ア-ン](?:[，、,][ア-ン])*', wd['w']):
                symbols = re.findall(r'[ア-ン]', wd['w'])
                cands = []
                for other in words:
                    if (other['page'] != wd['page']
                            or (0 if other['x'] < other['pw'] / 2 else 1) != col
                            or abs(other['y'] - wd['y']) >= 6
                            or other['x'] <= wd['x']):
                        continue
                    if re.fullmatch(r'[0-9０-９](?:[，、,][0-9０-９])*', other['w']):
                        digits = [d.translate(FW)
                                  for d in re.findall(r'[0-9０-９]', other['w'])]
                        if len(digits) == len(symbols):
                            cands.append((other['x'], digits))
                if cands:
                    rows.append({'page': wd['page'], 'col': col, 'y': wd['y'],
                                 'symbols': symbols,
                                 'digits': min(cands)[1]})
        if labels and len(rows) >= 3:
            labels.sort(key=lambda e: (e['page'], e['col'], e['y']))
            rows.sort(key=lambda e: (e['page'], e['col'], e['y']))
            ans, label_idx, current = {}, -1, None
            ok = True
            for row in rows:
                if row['symbols'][0] == 'ア':
                    label_idx += 1
                    if label_idx >= len(labels):
                        ok = False
                        break
                    current = labels[label_idx]['q']
                    ans[current] = {'answer': [], 'field': None, 'choices': 10}
                if current is None:
                    ok = False
                    break
                subs = ans[current]['answer']
                expect = kana_order[len(subs):len(subs) + len(row['symbols'])]
                if ''.join(row['symbols']) != expect:
                    ok = False
                    break
                subs.extend({'sub': s, 'answer': d}
                            for s, d in zip(row['symbols'], row['digits']))
            if ok and ans and label_idx == len(labels) - 1:
                return ans, 'kyotsu-table'
    # (b) 宅建式: 「問１ 問２ ... 問１０」の行と、その近くの正解番号だけの行
    # (宅建公式PDFでは間に空行が入るため数行先まで探す)
    lines = [ln.translate(FW) for ln in txt.splitlines()]
    ans = {}
    for i, ln in enumerate(lines):
        heads = re.findall(r'問\s*(\d{1,3})', ln)
        if len(heads) >= 5:
            for j in range(i + 1, min(i + 5, len(lines))):
                nums = re.findall(r'\b([1-9])\b', lines[j])
                if len(nums) == len(heads):
                    for h, n in zip(heads, nums):
                        ans[int(h)] = {'answer': n, 'field': None}
                    break
    if ans:
        return ans, 'takken-table'
    return {}, 'unknown'


def lines_from_words(words):
    """単語リストから行を復元する (pdftotext経路用)。pdfium_lines と同じ形"""
    lines = []
    by_page = {}
    for wd in words:
        by_page.setdefault(wd['page'], []).append(wd)
    for page in sorted(by_page):
        page_lines = []
        for wd in sorted(by_page[page], key=lambda w: (w['y'], w['x'])):
            for ln in page_lines[-4:]:
                if abs(ln['y'] - wd['y']) < 3:
                    ln['words'].append(wd)
                    break
            else:
                page_lines.append({'page': page, 'pw': wd['pw'], 'y': wd['y'],
                                   'words': [wd]})
        for ln in page_lines:
            ws = sorted(ln['words'], key=lambda w: w['x'])
            ln['x'] = ws[0]['x']
            ln['text'] = ''.join(w['w'] for w in ws)
            spaced = ws[0]['w']
            for prev, w in zip(ws, ws[1:]):
                if w['x'] - prev['x2'] > 4:
                    spaced += ' '
                spaced += w['w']
            ln['spaced'] = spaced
            lines.append(ln)
    lines.sort(key=lambda L: (L['page'], L['y']))
    return lines


def get_lines(pdf):
    """行リスト。PDFium優先、無ければ pdftotext 単語から復元"""
    lines = pdfium_lines(pdf)
    if not lines:
        words = pdftotext_words(pdf)
        lines = lines_from_words(words) if words else None
    if lines:
        # 空白グリフが制御文字になるPDFがあるため除去する
        for ln in lines:
            ln['text'] = re.sub(r'[\x00-\x1f\x7f]', '', ln['text'])
            ln['spaced'] = re.sub(r'[\x00-\x1f\x7f]', '', ln['spaced'])
    return lines


# ---- 解説付きPDF (問と解説が交互に載るタイプ) ----
# 対応形式: 問題ヘッダ「(N)」の直後に【答え】/【解説】マーカーで解説が続くもの。
# 正解は解説文中の「正解は②」「正解は、３．」等から抽出する。
EXP_MARKER_RE = re.compile(r'^【(?:答え|解説|解答・解説|解答)】')
PAREN_HEAD_RE = re.compile(r'^\(([0-9０-９]{1,3})\)')
INSTRUCTION_RE = re.compile(r'^【第[0-9０-９]{1,2}問】')
FIELD_HEAD_RE = re.compile(r'^問題\s*[⑴-⒇(].*[〜～]')
CIRCLED = '①②③④⑤⑥⑦⑧⑨'
EXP_ANSWER_RE = re.compile(r'(?:正解|答え)は[、，]?\s*[『「]?\s*([①-⑨]|[0-9０-９])')


def detect_explanation(lines):
    """解説付きPDFの検出。戻り値: dict or None (player.html の移植)"""
    if not lines:
        return None
    q_starts, exp_starts, instructions, field_heads = [], [], [], []
    for ln in lines:
        text = ln['text'].lstrip(' 　')
        left = ln['x'] < ln['pw'] * 0.25
        if left and EXP_MARKER_RE.match(text):
            exp_starts.append({'page': ln['page'], 'y_pt': ln['y']})
        elif left and INSTRUCTION_RE.match(text):
            instructions.append({'page': ln['page'], 'y_pt': ln['y']})
        elif FIELD_HEAD_RE.match(text):
            field_heads.append({'page': ln['page'], 'y_pt': ln['y']})
        elif left:
            m = PAREN_HEAD_RE.match(text)
            if m:
                q_starts.append({'q': int(m.group(1).translate(FW)),
                                 'page': ln['page'], 'y_pt': ln['y']})
    if len(q_starts) < 5 or len(exp_starts) < 5:
        return None

    def pos(s):
        return s['page'] * 100000 + s['y_pt']

    events = sorted([dict(s, kind='q') for s in q_starts] +
                    [dict(s, kind='e') for s in exp_starts], key=pos)
    pairs, pending, orphans = [], None, 0
    for ev in events:
        if ev['kind'] == 'q':
            if pending:
                pairs.append({'start': pending, 'exp': None})
            pending = ev
        elif pending:
            pairs.append({'start': pending, 'exp': ev})
            pending = None
        else:
            orphans += 1
    if pending:
        pairs.append({'start': pending, 'exp': None})
    paired = sum(1 for p in pairs if p['exp'])
    if paired < max(len(q_starts), len(exp_starts)) * 0.8:
        return None

    # 章ごとに番号が振り直される構成 (1から始まる連番の繰り返し) は
    # 内部で通し番号に振り直す
    q_seq = [p['start']['q'] for p in pairs]
    if len(set(q_seq)) != len(q_seq) and q_seq[0] == 1 and all(
            q_seq[i] == q_seq[i - 1] + 1 or q_seq[i] == 1
            for i in range(1, len(q_seq))):
        for i, p in enumerate(pairs):
            p['start'] = dict(p['start'], q=i + 1)

    problems = []
    seen, dup = set(), []
    for p in pairs:
        if p['start']['q'] in seen:
            dup.append(p['start']['q'])
        seen.add(p['start']['q'])
    if dup:
        problems.append(f"問題番号の重複: {sorted(set(dup))}")
    max_q = max(p['start']['q'] for p in pairs)
    missing = [q for q in range(1, max_q + 1) if q not in seen]
    if missing:
        problems.append(f'欠落: {missing}')
    no_exp = [p['start']['q'] for p in pairs if not p['exp']]
    if no_exp:
        problems.append(f'解説が見つからない問題: {no_exp}')
    if orphans:
        problems.append(f'対応する問題がない解説マーカー: {orphans}件')

    sorted_lines = sorted(lines, key=lambda L: (L['page'], L['y']))

    def block_text(frm, to):
        return ''.join(l['text'] for l in sorted_lines
                       if pos({'page': l['page'], 'y_pt': l['y']}) >= pos(frm)
                       and (to is None or
                            pos({'page': l['page'], 'y_pt': l['y']}) < pos(to)))

    answers, choices_by_q, missing_answers = {}, {}, []
    for i, pair in enumerate(pairs):
        q = pair['start']['q']
        next_q = pairs[i + 1]['start'] if i + 1 < len(pairs) else None
        if pair['exp']:
            m = EXP_ANSWER_RE.search(block_text(pair['exp'], next_q))
            if m:
                circled = CIRCLED.find(m.group(1))
                answers[q] = {'answer': str(circled + 1) if circled >= 0
                              else m.group(1).translate(FW), 'field': None}
                if circled >= 0:
                    choices_by_q[q] = 2  # ①②形式は○×問題
            else:
                missing_answers.append(q)
        else:
            missing_answers.append(q)
        if q not in choices_by_q:
            marks = set()
            for l in sorted_lines:
                lp = pos({'page': l['page'], 'y_pt': l['y']})
                if lp < pos(pair['start']):
                    continue
                if pair['exp'] and lp >= pos(pair['exp']):
                    break
                if not pair['exp'] and next_q and lp >= pos(next_q):
                    break
                m = re.match(r'\s*([1-9])\)', l['text'])
                if m:
                    marks.add(int(m.group(1)))
            if marks and max(marks) >= 2:
                choices_by_q[q] = max(marks)
    return {'pairs': pairs, 'instructions': instructions,
            'field_heads': field_heads, 'answers': answers,
            'choices_by_q': choices_by_q, 'missing_answers': missing_answers,
            'problems': problems, 'max_q': max_q}


def _segments_between(start, end, page_sizes, last_page, head_y, lines):
    """開始位置から終了境界までの切り出し区間 (pt座標)"""
    top_margin = 16 * 72 / 200
    bottom_gap = 20 * 72 / 200

    def footer_y(p):
        return page_sizes[p - 1][1] * 0.933

    end_page = end['page'] if end else None
    end_y = end['y_pt'] - bottom_gap if end else None
    # 終了境界が次ページ上部 (分野見出し・指示文など) で、その上に本文行が
    # 無ければ、見出しページを巻き込まないよう前ページ末尾で止める
    if end and end['page'] > start['page'] and end['y_pt'] < 170:
        above = [l for l in lines
                 if l['page'] == end['page'] and l['y'] < end['y_pt'] - 2
                 and l['x'] < l['pw'] * 0.25 and len(l['text'].strip()) >= 8
                 and not EXP_MARKER_RE.match(l['text'].strip())
                 and not INSTRUCTION_RE.match(l['text'].strip())
                 and not FIELD_HEAD_RE.match(l['text'].strip())
                 and not APPENDIX_HEAD_RE.match(l['text'].strip())
                 and not TAIL_HEAD_RE.match(l['text'].strip())
                 and not CHAPTER_HEAD_RE.match(l['text'].strip())
                 and not SECTION_BOUNDARY_RE.match(l['text'].strip())]
        if not above:
            end_page = end['page'] - 1
            end_y = footer_y(end_page)
    y0 = max(0, start['y_pt'] - top_margin)
    segments = []
    if end_page == start['page']:
        return [(start['page'], y0, end_y)]
    segments.append((start['page'], y0, footer_y(start['page'])))
    if end_page is not None:
        for cp in range(start['page'] + 1, end_page):
            segments.append((cp, head_y, footer_y(cp)))
        if end_page > start['page']:
            segments.append((end_page, head_y, end_y))
    elif last_page and last_page > start['page']:
        for cp in range(start['page'] + 1, min(last_page, len(page_sizes)) + 1):
            segments.append((cp, head_y, footer_y(cp)))
    return segments


def compute_explanation_segments(det, page_sizes, last_page, lines):
    """解説付きPDFの切り出し区間。戻り値: [{q, segments, exp_segments}]"""
    top_margin = 16 * 72 / 200
    all_y = [y for p in det['pairs']
             for y in ([p['start']['y_pt'], p['exp']['y_pt']] if p['exp']
                       else [p['start']['y_pt']])]
    head_y = min(120 * 72 / 200, max(0, min(all_y) - top_margin))

    def pos(s):
        return s['page'] * 100000 + s['y_pt']

    boundaries = sorted(
        [dict(s, kind='ins') for s in det['instructions']] +
        [dict(s, kind='field') for s in det['field_heads']], key=pos)
    plans = []
    for i, pair in enumerate(det['pairs']):
        prev = det['pairs'][i - 1] if i > 0 else None
        next_q = det['pairs'][i + 1]['start'] if i + 1 < len(det['pairs']) else None
        q_start = pair['start']
        for b in boundaries:
            if (b['kind'] == 'ins' and pos(b) < pos(pair['start'])
                    and (not prev or not prev['exp'] or pos(b) > pos(prev['exp']))
                    and (not prev or pos(b) > pos(prev['start']))):
                q_start = b
        q_end = pair['exp'] or next_q or next(
            (b for b in boundaries if pos(b) > pos(pair['start'])), None)
        segments = _segments_between(q_start, q_end, page_sizes, last_page,
                                     head_y, lines)
        exp_segments = None
        if pair['exp']:
            after = sorted([b for b in [next_q] + boundaries
                            if b and pos(b) > pos(pair['exp'])], key=pos)
            exp_segments = _segments_between(
                pair['exp'], after[0] if after else None, page_sizes,
                last_page, head_y, lines)
        plans.append({'q': pair['start']['q'], 'segments': segments,
                      'exp_segments': exp_segments})
    return plans


# ---- 解説付きPDF (別冊型) ----
# 型A (1ファイル): 前半に問題、後半「解答・解説」見出しの後に
# 「問N 正解 X」+解説が連番で並ぶもの。正解Xは A〜D / 数字 / ①〜⑨ / ア〜エ。
# 型B (別ファイル): 解答PDF側に「(N) ─ 解答 X」+解説が問ごとに並ぶもの。
APPENDIX_ENTRY_RE = re.compile(
    r'^問\s*([0-9０-９]{1,3})\s*[：:]?\s*正解\s*'
    r'([A-Da-dＡ-Ｄ]|[0-9０-９]|[①-⑨]|[アイウエ])')
APPENDIX_HEAD_RE = re.compile(r'^(?:解答・解説|解答と解説|解説・解答|正解・解説|解答編|解説編)\s*$')
TAIL_HEAD_RE = re.compile(r'^(?:本章の出典|出典一覧|参考文献|奥付)')
ANSWER_EXP_ENTRY_RE = re.compile(
    r'^\(([0-9０-９]{1,3})\)\s*[─\-―—]?\s*(?:解答|正解)\s*'
    r'([A-Da-dＡ-Ｄ]|[0-9０-９]|[①-⑨])?')
SECTION_BOUNDARY_RE = re.compile(r'^(?:一次試験|二次試験)|^[A-ZＡ-Ｚ]?\s*全文訳')


def _normalize_answer_mark(mark):
    circled = CIRCLED.find(mark)
    if circled >= 0:
        return str(circled + 1)
    half = mark.translate(str.maketrans('ＡＢＣＤａｂｃｄ', 'ABCDABCD'))
    if re.fullmatch(r'[A-D]', half):
        return str(ord(half) - 64)
    return mark.translate(FW)


def _pos(s):
    return s['page'] * 100000 + s['y_pt']


def detect_starts_lines(lines):
    """行リストから問題開始位置を検出 (player.html detectStarts の簡易移植)"""
    starts = []
    for ln in lines:
        if ln['x'] >= ln['pw'] * 0.25:
            continue
        text = ln['text'].lstrip(' 　')
        for rx in LINE_HEAD_RES:
            m = rx.match(text)
            if m:
                starts.append({'q': int(m.group(1).translate(FW)),
                               'page': ln['page'], 'y_pt': ln['y']})
                break
    dedup = []
    for s in starts:
        if dedup and s['q'] == dedup[-1]['q'] and s['page'] == dedup[-1]['page']:
            continue
        dedup.append(s)
    return dedup


def detect_appendix_explanation(lines):
    """別冊型 (1ファイル) の検出。戻り値: dict or None (player.html の移植)"""
    if not lines:
        return None
    entries, headings, tail_heads = [], [], []
    for ln in lines:
        text = ln['text'].lstrip(' 　')
        if ln['x'] < ln['pw'] * 0.25:
            m = APPENDIX_ENTRY_RE.match(text)
            if m:
                entries.append({'q': int(m.group(1).translate(FW)),
                                'answer': _normalize_answer_mark(m.group(2)),
                                'page': ln['page'], 'y_pt': ln['y']})
                continue
        if APPENDIX_HEAD_RE.match(text):
            headings.append({'page': ln['page'], 'y_pt': ln['y']})
        elif TAIL_HEAD_RE.match(text):
            tail_heads.append({'page': ln['page'], 'y_pt': ln['y']})
    if len(entries) < 3 or entries[0]['q'] != 1:
        return None
    # 番号は連番か、章ごとに1から振り直される連番の繰り返しのみ受け付ける
    if not all(entries[i]['q'] == entries[i - 1]['q'] + 1
               or entries[i]['q'] == 1 for i in range(1, len(entries))):
        return None
    max_q = len(entries)
    first_entry = entries[0]
    heading = None
    for h in headings:
        if _pos(h) < _pos(first_entry):
            heading = h
    boundary = heading or first_entry
    entry_pos = {_pos(e) for e in entries}
    starts_all = [s for s in detect_starts_lines(lines)
                  if _pos(s) < _pos(boundary) and _pos(s) not in entry_pos]
    # 問題側も同じ番号列 (章ごとの振り直し含む) で順に対応付ける
    matched, idx = {}, 0
    for s in starts_all:
        if idx < len(entries) and s['q'] == entries[idx]['q']:
            matched[idx] = dict(s, q=idx + 1)
            idx += 1
    if len(matched) < 3 or len(matched) < max_q * 0.8:
        return None
    pairs, problems, answers, missing_answers = [], [], {}, []
    for i, entry in enumerate(entries):
        seq = i + 1
        pairs.append({'start': matched.get(i), 'exp': entry})
        if i not in matched:
            problems.append(f'問題が見つからない: 通し{seq}問目')
        answers[seq] = {'answer': entry['answer'], 'field': None}
    # 選択肢数 (問題ブロックの A〜D / 1)〜 行頭マーカーから推定)
    choices_by_q = {}
    sorted_lines = sorted(lines, key=lambda L: (L['page'], L['y']))
    for i, pair in enumerate(pairs):
        if not pair['start']:
            continue
        next_start = next((p['start'] for p in pairs[i + 1:] if p['start']), None)
        end = next_start or boundary
        letters, digit_max = set(), 0
        for l in sorted_lines:
            lp = l['page'] * 100000 + l['y']
            if lp < _pos(pair['start']):
                continue
            if lp >= _pos(end):
                break
            text = l['text'].lstrip(' 　')
            lm = re.match(r'([A-DＡ-Ｄ])(?![A-Za-z])', text)
            if lm:
                letters.add(int(_normalize_answer_mark(lm.group(1))))
            dm = re.match(r'([1-9])[)）]', text)
            if dm:
                digit_max = max(digit_max, int(dm.group(1)))
        # A・B 両方の行頭があるときだけ選択肢マーカーとみなす
        letter_max = max(letters) if {1, 2} <= letters else 0
        count = max(letter_max, digit_max)
        if count >= 2:
            choices_by_q[pair['start']['q']] = count
    boundaries = [h for h in tail_heads if _pos(h) > _pos(first_entry)]
    return {'kind': 'appendix', 'pairs': pairs, 'heading': heading,
            'boundaries': boundaries, 'answers': answers,
            'choices_by_q': choices_by_q, 'missing_answers': missing_answers,
            'problems': problems, 'max_q': max_q}


def compute_appendix_segments(det, page_sizes, last_page, lines):
    """別冊型 (1ファイル) の切り出し区間。戻り値: [{q, segments, exp_segments}]"""
    top_margin = 16 * 72 / 200
    all_y = [s['y_pt'] for p in det['pairs']
             for s in (p['start'], p['exp']) if s]
    head_y = min(120 * 72 / 200, max(0, min(all_y) - top_margin))
    first_exp = next(p['exp'] for p in det['pairs'] if p['exp'])
    plans = []
    for i, pair in enumerate(det['pairs']):
        if not pair['start']:
            continue
        next_start = next((p['start'] for p in det['pairs'][i + 1:]
                           if p['start']), None)
        q_end = next_start or det['heading'] or first_exp
        segments = _segments_between(pair['start'], q_end, page_sizes,
                                     last_page, head_y, lines)
        exp_segments = None
        if pair['exp']:
            next_exp = next((p['exp'] for p in det['pairs'][i + 1:]
                             if p['exp']), None)
            after = sorted([b for b in [next_exp] + det['boundaries']
                            if b and _pos(b) > _pos(pair['exp'])], key=_pos)
            exp_segments = _segments_between(pair['exp'],
                                             after[0] if after else None,
                                             page_sizes, last_page, head_y, lines)
        plans.append({'q': pair['start']['q'], 'segments': segments,
                      'exp_segments': exp_segments})
    return plans


def detect_answer_explanation(lines):
    """別ファイル型: 解答PDF側の「(N) ─ 解答 X」+解説を検出する"""
    if not lines:
        return None
    sorted_lines = sorted(lines, key=lambda L: (L['page'], L['y']))
    entries, boundaries = [], []
    for i, ln in enumerate(sorted_lines):
        text = ln['text'].lstrip(' 　')
        if SECTION_BOUNDARY_RE.match(text):
            boundaries.append({'page': ln['page'], 'y_pt': ln['y']})
        if ln['x'] >= ln['pw'] * 0.25:
            continue
        m = ANSWER_EXP_ENTRY_RE.match(text)
        mark = m.group(2) if m else None
        if not m:
            # 「(N)」と「─解答 X」が別行に分かれる教材がある (文字サイズ差で行が割れる)
            pm = re.match(r'^\(([0-9０-９]{1,3})\)\s*$', text)
            if not pm:
                continue
            found = False
            for nl in sorted_lines[i + 1:i + 3]:
                if nl['page'] != ln['page'] or nl['y'] - ln['y'] > 10:
                    break
                nm = re.match(r'^[─\-―—]?\s*(?:解答|正解)\s*'
                              r'([A-Da-dＡ-Ｄ]|[0-9０-９]|[①-⑨])?',
                              nl['text'].lstrip(' 　'))
                if nm:
                    m, mark, found = pm, nm.group(1), True
                    break
            if not found:
                continue
        if not mark:
            # 正解の数字だけ少し下の別行にある教材がある (大きな文字で組まれる等)
            for nl in sorted_lines[i + 1:i + 4]:
                if nl['page'] != ln['page'] or nl['y'] - ln['y'] > 12:
                    break
                t = nl['text'].strip()
                if re.fullmatch(r'[0-9０-９]|[A-DＡ-Ｄ]|[①-⑨]', t):
                    mark = t
                    break
        entries.append({'q': int(m.group(1).translate(FW)),
                        'answer': _normalize_answer_mark(mark) if mark else None,
                        'page': ln['page'], 'y_pt': ln['y']})
    if len(entries) < 5 or entries[0]['q'] != 1:
        return None
    if any(entries[i]['q'] <= entries[i - 1]['q'] for i in range(1, len(entries))):
        return None
    max_q = entries[-1]['q']
    if len(entries) < max_q * 0.8:
        return None
    answers, missing_answers, problems = {}, [], []
    seen = {e['q'] for e in entries}
    for q in range(1, max_q + 1):
        if q not in seen:
            problems.append(f'解説が見つからない問題: 問{q}')
    for e in entries:
        if e['answer']:
            answers[e['q']] = {'answer': e['answer'], 'field': None}
        else:
            missing_answers.append(e['q'])
    return {'kind': 'answer-file', 'entries': entries, 'boundaries': boundaries,
            'answers': answers, 'missing_answers': missing_answers,
            'problems': problems, 'max_q': max_q}


def compute_answer_explanation_segments(det, page_sizes, last_page, lines):
    """別ファイル型の解説切り出し区間 (解答PDF側)。戻り値: [{q, exp_segments}]"""
    top_margin = 16 * 72 / 200
    head_y = min(120 * 72 / 200,
                 max(0, min(e['y_pt'] for e in det['entries']) - top_margin))
    plans = []
    for i, entry in enumerate(det['entries']):
        nxt = det['entries'][i + 1] if i + 1 < len(det['entries']) else None
        after = sorted([b for b in [nxt] + det['boundaries']
                        if b and _pos(b) > _pos(entry)], key=_pos)
        plans.append({'q': entry['q'],
                      'exp_segments': _segments_between(
                          entry, after[0] if after else None,
                          page_sizes, last_page, head_y, lines)})
    return plans


# ---- 解説付きPDF (教科書レイアウト / 章ごと振り直し) ----
# 型C (章ブロック型): 問題ヘッダ「N ★★ □□□」と解説ヘッダ「N ○/×」が
# 章ごとにブロックで交互に載り、番号は章ごとに振り直される一問一答形式。
# 型D (見出し交互型): 問題ページ (CHECK! 行が目印) と「解説」見出し+
# 「正解 N」の解説ページが交互に載る教科書レイアウト (サイドバー付き)。
# どちらも内部では通し番号に振り直して問題・解説・正解を対応付ける。
TEXTBOOK_Q_RE = re.compile(r'^.{0,3}?([0-9０-９]{1,2})\s*★+\s*□*\s*$')
TEXTBOOK_E_RE = re.compile(r'^([0-9０-９]{1,2})\s*([○×]).{0,2}$')
CHAPTER_HEAD_RE = re.compile(r'^(?:Chapter|chapter|CHAPTER)\b')


def _textbook_result(pairs, boundaries, answers, choices_by_q, problems):
    missing = [p['start']['q'] for p in pairs
               if p['start']['q'] not in answers]
    return {'kind': 'textbook', 'pairs': pairs, 'boundaries': boundaries,
            'answers': answers, 'choices_by_q': choices_by_q,
            'missing_answers': missing, 'problems': problems,
            'max_q': len(pairs)}


def detect_textbook_explanation(lines):
    """教科書レイアウト (章ブロック型/見出し交互型) の検出。戻り値: dict or None"""
    if not lines:
        return None
    sorted_lines = sorted(lines, key=lambda L: (L['page'], L['y']))
    boundaries = [{'page': ln['page'], 'y_pt': ln['y']} for ln in sorted_lines
                  if ln['x'] < ln['pw'] * 0.35
                  and CHAPTER_HEAD_RE.match(ln['text'].lstrip(' 　'))]

    # 型C: 「N ★」問題ヘッダと「N ○/×」解説ヘッダ
    q_heads, e_heads = [], []
    for ln in sorted_lines:
        if ln['x'] >= ln['pw'] * 0.3:
            continue
        text = ln['text'].strip()
        m = TEXTBOOK_Q_RE.match(text)
        if m and '□' in text:
            q_heads.append({'n': int(m.group(1).translate(FW)),
                            'page': ln['page'], 'y_pt': ln['y']})
            continue
        if '□' in text and re.match(r'^.{0,3}?★+□+$', text):
            # 問題番号だけ少し下の別行に割れる教材がある
            for nl in sorted_lines:
                if (nl['page'] == ln['page'] and abs(nl['y'] - ln['y']) <= 6
                        and nl['x'] < nl['pw'] * 0.3
                        and re.fullmatch(r'[0-9０-９]{1,2}', nl['text'].strip())):
                    q_heads.append({'n': int(nl['text'].strip().translate(FW)),
                                    'page': ln['page'], 'y_pt': ln['y']})
                    break
            continue
        m = TEXTBOOK_E_RE.match(text)
        if m:
            e_heads.append({'n': int(m.group(1).translate(FW)),
                            'mark': m.group(2),
                            'page': ln['page'], 'y_pt': ln['y']})
    if len(q_heads) >= 5 and len(e_heads) >= 5 and q_heads[0]['n'] == 1:
        paired = sum(1 for qh, eh in zip(q_heads, e_heads)
                     if qh['n'] == eh['n'] and _pos(eh) > _pos(qh))
        if paired >= max(len(q_heads), len(e_heads)) * 0.8:
            pairs, answers, choices_by_q, problems = [], {}, {}, []
            for i, qh in enumerate(q_heads):
                seq = i + 1
                eh = e_heads[i] if i < len(e_heads) else None
                if eh and (eh['n'] != qh['n'] or _pos(eh) < _pos(qh)):
                    problems.append(f'解説の番号が対応しない: 通し{seq}問目'
                                    f"(問題{qh['n']} / 解説{eh['n']})")
                    eh = None
                if not eh:
                    problems.append(f'解説が見つからない問題: 通し{seq}問目')
                pairs.append({'start': {'q': seq, 'page': qh['page'],
                                        'y_pt': qh['y_pt']},
                              'exp': ({'page': eh['page'], 'y_pt': eh['y_pt']}
                                      if eh else None)})
                if eh:
                    answers[seq] = {'answer': '1' if eh['mark'] == '○' else '2',
                                    'field': None}
                    choices_by_q[seq] = 2  # ○×の2択 (○=1、×=2)
            if len(e_heads) > len(q_heads):
                problems.append('対応する問題がない解説ヘッダ: '
                                f'{len(e_heads) - len(q_heads)}件')
            return _textbook_result(pairs, boundaries, answers,
                                    choices_by_q, problems)

    # 型D: CHECK! 行のある問題ページと「解説」見出しの解説ページが交互
    checks, exp_heads = [], []
    for ln in sorted_lines:
        text = ln['text'].strip()
        if 'CHECK!' in text and ln['x'] < ln['pw'] * 0.6:
            checks.append({'page': ln['page'], 'y_pt': ln['y']})
        elif text.replace(' ', '').replace('　', '') == '解説' \
                and ln['x'] < ln['pw'] * 0.35:
            exp_heads.append({'page': ln['page'], 'y_pt': ln['y']})
    if len(checks) >= 2 and len(exp_heads) >= 2:
        events = sorted([dict(c, kind='q') for c in checks] +
                        [dict(e, kind='e') for e in exp_heads], key=_pos)
        # 問題→解説の交互になっているか (解説が先に来る/連続する場合は対象外)
        kinds = [ev['kind'] for ev in events]
        if kinds[0] == 'q' and all(kinds[i] != kinds[i - 1]
                                   for i in range(1, len(kinds))):
            pairs, answers, choices_by_q, problems = [], {}, {}, []
            for i, check in enumerate(checks):
                seq = i + 1
                exp = exp_heads[i] if i < len(exp_heads) else None
                # 問題開始は CHECK! 行の少し上 (章タイトルを含む)
                start = {'q': seq, 'page': check['page'],
                         'y_pt': max(0, check['y_pt'] - 75)}
                next_q = ({'page': checks[i + 1]['page'],
                           'y_pt': max(0, checks[i + 1]['y_pt'] - 75)}
                          if i + 1 < len(checks) else None)
                if exp:
                    block = ''.join(
                        l['text'] for l in sorted_lines
                        if _pos({'page': l['page'], 'y_pt': l['y']}) >= _pos(exp)
                        and (next_q is None or
                             _pos({'page': l['page'], 'y_pt': l['y']}) < _pos(next_q)))
                    m = re.search(r'正解\s*([0-9０-９])', block)
                    if m:
                        answers[seq] = {'answer': m.group(1).translate(FW),
                                        'field': None}
                    else:
                        problems.append(f'正解表記が見つからない: 通し{seq}問目')
                else:
                    problems.append(f'解説が見つからない問題: 通し{seq}問目')
                # 選択肢数 (問題ブロックの行頭 １〜９ マーカーから推定。
                # ページ番号等の単独数字を拾わないよう 1から連続する範囲だけ数える)
                digit_marks = set()
                for l in sorted_lines:
                    lp = _pos({'page': l['page'], 'y_pt': l['y']})
                    if lp < _pos(start):
                        continue
                    if exp and lp >= _pos(exp):
                        break
                    dm = re.match(r'\s*([1-9１-９])(?![0-9０-９])', l['text'])
                    if dm:
                        digit_marks.add(int(dm.group(1).translate(FW)))
                digit_max = 0
                while digit_max + 1 in digit_marks:
                    digit_max += 1
                if digit_max >= 2:
                    choices_by_q[seq] = digit_max
                pairs.append({'start': start,
                              'exp': ({'page': exp['page'],
                                       'y_pt': exp['y_pt']} if exp else None)})
            if answers:
                return _textbook_result(pairs, boundaries, answers,
                                        choices_by_q, problems)
    return None


def compute_textbook_segments(det, page_sizes, last_page, lines):
    """教科書レイアウトの切り出し区間。戻り値: [{q, segments, exp_segments}]"""
    top_margin = 16 * 72 / 200
    all_y = [s['y_pt'] for p in det['pairs']
             for s in (p['start'], p['exp']) if s]
    head_y = min(120 * 72 / 200, max(0, min(all_y) - top_margin))
    plans = []
    for i, pair in enumerate(det['pairs']):
        next_q = det['pairs'][i + 1]['start'] if i + 1 < len(det['pairs']) else None
        # 章見出しが問題直上にある場合は問題画像に含める
        q_start = pair['start']
        for b in det['boundaries']:
            if (b['page'] == q_start['page'] and b['y_pt'] < q_start['y_pt']
                    and q_start['y_pt'] - b['y_pt'] < 90):
                q_start = {'page': b['page'], 'y_pt': b['y_pt']}
        q_ends = sorted([e for e in [pair['exp'], next_q]
                         + [b for b in det['boundaries']
                            if _pos(b) > _pos(pair['start'])]
                         if e and _pos(e) > _pos(pair['start'])], key=_pos)
        segments = _segments_between(q_start, q_ends[0] if q_ends else None,
                                     page_sizes, last_page, head_y, lines)
        exp_segments = None
        if pair['exp']:
            next_exp = det['pairs'][i + 1]['exp'] \
                if i + 1 < len(det['pairs']) else None
            e_ends = sorted([e for e in [next_q, next_exp]
                             + [b for b in det['boundaries']
                                if _pos(b) > _pos(pair['exp'])]
                             if e and _pos(e) > _pos(pair['exp'])], key=_pos)
            exp_segments = _segments_between(pair['exp'],
                                             e_ends[0] if e_ends else None,
                                             page_sizes, last_page, head_y,
                                             lines)
        plans.append({'q': pair['start']['q'], 'segments': segments,
                      'exp_segments': exp_segments})
    return plans


def detect_paren_starts(lines):
    """問題ヘッダ「(N)」の開始位置 (別ファイル型の相手側など用)。
    「(1)から(17)まで」のような指示文の範囲表記は除く"""
    starts = []
    for ln in lines:
        if ln['x'] >= ln['pw'] * 0.25:
            continue
        m = re.match(r'^\(([0-9０-９]{1,3})\)(?!\()', ln['text'].lstrip(' 　'))
        if m:
            starts.append({'q': int(m.group(1).translate(FW)),
                           'page': ln['page'], 'y_pt': ln['y']})
    dedup = []
    for s in starts:
        if dedup and s['q'] == dedup[-1]['q'] and s['page'] == dedup[-1]['page']:
            continue
        dedup.append(s)
    return dedup



def looks_like_answer_table(lines, starts):
    """問題PDF側が解答表らしいか (問題/解答の取り違え検知)。
    開始位置の行が「問1 エ」「問1 (ｳ) 2 3点」のような正解行ばかりなら True"""
    if not starts or len(starts) < 3:
        return False
    hits = 0
    for s_ in starts:
        line = next((l for l in lines if l['page'] == s_['page']
                     and abs(l['y'] - s_['y_pt']) < 3), None)
        if not line:
            continue
        text = line['text'].lstrip(' 　')
        if (re.match(r'^問\s*[0-9０-９]+\s*[アイウエ]', text)
                or re.match(r'^問\s*[0-9０-９]+\s*\(\s*[ｱ-ｵ]', text)
                or (len(re.findall(r'問\s*[0-9０-９]+', text)) >= 2
                    and len(text) < 60)):
            hits += 1
    return hits >= len(starts) * 0.6

DAI_RE = re.compile(r'^第([0-9０-９]{1,2})問$')
KAKKO_RE = re.compile(r'^【問([0-9０-９]{1,3})】')
NUM_RE = re.compile(r'^[0-9０-９]{1,3}$')


def detect_text(qs_pdf):
    """テキスト層から問題開始位置を検出。戻り値: [{q,page,y_pt}] or None
    対応ヘッダ: 「問N」(1単語) / 「問」+「N」(2単語, 神奈川高校入試) /
    「第N問」(共通テスト大問) / 「【問N】」(宅建)"""
    words = pdftotext_words(qs_pdf)
    if not words:
        return None
    starts = []
    for i, wd in enumerate(words):
        if wd['x'] >= wd['pw'] * 0.25:
            continue  # ヘッダは左マージン。本文中の「問N」参照を除く
        hm = HEADER_RE.match(wd['w']) or DAI_RE.match(wd['w']) or KAKKO_RE.match(wd['w'])
        if hm:
            starts.append({'q': int(hm.group(1).translate(FW)), 'page': wd['page'],
                           'y_pt': wd['y']})
        elif wd['w'] == '問' and i + 1 < len(words):
            nx = words[i + 1]
            if (nx['page'] == wd['page'] and abs(nx['y'] - wd['y']) < 3
                    and 0 <= nx['x'] - wd['x2'] < 20 and NUM_RE.match(nx['w'])):
                starts.append({'q': int(nx['w'].translate(FW)), 'page': wd['page'],
                               'y_pt': wd['y']})
    # 同一問題の重複検出を除去 (ページ見出し等の再掲)
    dedup = []
    for s in starts:
        if dedup and s['q'] == dedup[-1]['q'] and s['page'] == dedup[-1]['page']:
            continue
        dedup.append(s)
    return dedup or None


LINE_HEAD_RES = [
    re.compile(r'^【問([0-9０-９]{1,3})】'),          # 宅建
    re.compile(r'^第([0-9０-９]{1,2})問(?![0-9０-９])'),  # 共通テスト大問
    re.compile(r'^問([0-9０-９]{1,3})(?![0-9０-９])'),    # IPA式・神奈川式 (行頭)
]


def detect_text_pdfium(qs_pdf):
    """PDFiumの文字座標から問題開始位置を検出。戻り値: [{q,page,y_pt}] or None
    pdftotextで日本語が取れないPDF (フォント未埋め込み等) 用。行頭ヘッダのみ拾う"""
    lines = pdfium_lines(qs_pdf)
    if not lines:
        return None
    starts = []
    for ln in lines:
        text = ln['text'].lstrip(' 　')
        offset = len(ln['text']) - len(text)
        for rx in LINE_HEAD_RES:
            m = rx.match(text)
            if m:
                x = ln['chars'][offset]['x'] if offset < len(ln['chars']) else ln['x']
                if x < ln['pw'] * 0.25:  # ヘッダは左マージン
                    starts.append({'q': int(m.group(1).translate(FW)),
                                   'page': ln['page'], 'y_pt': ln['y']})
                break
    dedup = []
    for s in starts:
        if dedup and s['q'] == dedup[-1]['q'] and s['page'] == dedup[-1]['page']:
            continue
        dedup.append(s)
    return dedup or None


RAPID_HEAD = re.compile(r'^(?:【?[問间門聞閃][0-9０-９]{0,3}|第[0-9０-９]{1,2}[問间門聞閃])')


def detect_ocr_rapid(page_pngs, dpi):
    """RapidOCR (pip: rapidocr-onnxruntime) で検出。tesseract が無い環境用。"""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    engine = RapidOCR()
    starts = []
    for page, path in enumerate(page_pngs, 1):
        w = Image.open(path).width
        result, _ = engine(path)
        for box, txt, _score in (result or []):
            x = min(p[0] for p in box)
            y = min(p[1] for p in box)
            if w * 0.05 <= x < w * 0.16 and RAPID_HEAD.match(txt.strip()):
                starts.append({'page': page, 'y_pt': y * 72 / dpi, 'raw': txt.strip()[:12]})
    starts.sort(key=lambda s: (s['page'], s['y_pt']))
    dedup = []
    for s in starts:
        if dedup and s['page'] == dedup[-1]['page'] and s['y_pt'] - dedup[-1]['y_pt'] < 11:
            continue
        dedup.append(s)
    for i, s in enumerate(dedup, 1):
        s['q'] = i
    return dedup or None


def detect_ocr(page_pngs, dpi):
    """OCRで問題開始位置を検出。戻り値: [{q,page,y_pt}] (qは出現順)"""
    if subprocess.run(['which', 'tesseract'], capture_output=True).returncode != 0:
        return detect_ocr_rapid(page_pngs, dpi)
    starts = []
    for page, path in enumerate(page_pngs, 1):
        w = Image.open(path).width
        out = subprocess.run(['tesseract', path, 'stdout', '--psm', '6', '-l', 'jpn', 'tsv'],
                             capture_output=True, text=True).stdout
        rows = list(csv.DictReader(io.StringIO(out), delimiter='\t', quoting=csv.QUOTE_NONE))
        lines = {}
        for r in rows:
            if r['level'] != '5' or not r['text'].strip():
                continue
            lines.setdefault((r['block_num'], r['par_num'], r['line_num']), []).append(r)
        for words in lines.values():
            words.sort(key=lambda x: int(x['left']))
            for wd in words[:3]:
                left = int(wd['left'])
                # 既存AP実績: 200dpiで left 100..200px ≒ ページ幅の 7%..14%
                if w * 0.05 <= left < w * 0.16 and (OCR_FULL.match(wd['text'].strip())
                                                    or OCR_MERGED.match(wd['text'].strip())):
                    starts.append({'page': page, 'y_pt': int(wd['top']) * 72 / dpi,
                                   'raw': wd['text'].strip()})
                    break
    starts.sort(key=lambda s: (s['page'], s['y_pt']))
    dedup = []
    for s in starts:
        if dedup and s['page'] == dedup[-1]['page'] and s['y_pt'] - dedup[-1]['y_pt'] < 11:
            continue
        dedup.append(s)
    for i, s in enumerate(dedup, 1):
        s['q'] = i
    return dedup or None


def validate(starts, expected):
    """検出結果が 1..expected の連番か。問題点リストを返す"""
    problems = []
    if starts is None:
        return ['検出ゼロ']
    qs = [s['q'] for s in starts]
    if expected and len(qs) != expected:
        problems.append(f'検出数 {len(qs)} != 期待 {expected}')
    if qs != sorted(qs):
        problems.append('問題番号が単調増加でない')
    if expected:
        missing = [q for q in range(1, expected + 1) if q not in qs]
        if missing:
            problems.append(f'欠落: {missing}')
    return problems


def compute_segments(starts, page_sizes, last_page=None):
    """通常形式の切り出し区間 (pt座標)。player.html computeSegments の移植"""
    top_margin = 16 * 72 / 200
    bottom_gap = 20 * 72 / 200
    head_y = min(120 * 72 / 200,
                 max(0, min(s['y_pt'] for s in starts) - top_margin))
    plans = []
    for i, s in enumerate(starts):
        p = s['page']
        footer_y = page_sizes[p - 1][1] * 0.933
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        y0 = max(0, s['y_pt'] - top_margin)
        segments = []
        if nxt and nxt['page'] == p:
            segments.append((p, y0, nxt['y_pt'] - bottom_gap))
        else:
            segments.append((p, y0, footer_y))
            if nxt:
                cp = p + 1
                while cp < nxt['page']:
                    segments.append((cp, head_y, page_sizes[cp - 1][1] * 0.933))
                    cp += 1
                if cp == nxt['page']:
                    segments.append((cp, head_y, nxt['y_pt'] - bottom_gap))
            elif last_page and last_page > p:
                # 最終問題が次ページ以降に続く場合 (--last-page 指定時のみ。
                # 既定では正解表等の後続ページを巻き込まないよう開始ページで止める)
                for cp in range(p + 1, min(last_page, len(page_sizes)) + 1):
                    segments.append((cp, head_y, page_sizes[cp - 1][1] * 0.933))
        plans.append({'q': s['q'], 'segments': segments, 'exp_segments': None})
    return plans


def crop_plans(page_pngs, plans, out_dir, dpi):
    """切り出し区間プラン [{q, name, segments:[(page,y0_pt,y1_pt)]}] から画像を作る。
    定数はページサイズ比 (AP実績: 200dpi, 1432x2026px での値を換算)。"""
    scale = dpi / 72.0
    pages = {}

    def page_img(p):
        if p not in pages:
            pages[p] = Image.open(page_pngs[p - 1]).convert('L')
        return pages[p]

    results = []
    for plan in plans:
        q = plan['q']
        im0 = page_img(plan['segments'][0][0])
        W, H = im0.size
        x0 = int(W * 0.063)              # AP: 90/1432
        imgs = []
        for pg, y0_pt, y1_pt in plan['segments']:
            a_ = max(0, int(y0_pt * scale))
            b_ = min(page_img(pg).height, int(y1_pt * scale))
            if b_ <= a_:
                continue
            arr = np.array(page_img(pg))
            seg = arr[a_:b_, x0:W]
            # 右端の縦線ノイズを避けてインク行を判定し、上下の余白をトリム
            for _ in range(2):
                core = seg[:, :-52] if seg.shape[1] > 200 else seg
                rows = (core < 140).sum(axis=1) >= 8
                idx = np.where(rows)[0]
                if len(idx):
                    seg = seg[:int(idx.max()) + 26, :]
                core = seg[:, :-52] if seg.shape[1] > 200 else seg
                rows = (core < 140).sum(axis=1) >= 8
                idx = np.where(rows)[0]
                if len(idx) and idx.min() > 8:
                    seg = seg[int(idx.min()) - 6:, :]
            if (seg < 140).any():
                imgs.append(Image.fromarray(seg))
        if not imgs:
            results.append({'q': q, 'name': plan['name'], 'error': 'empty crop'})
            continue
        cw = max(im.width for im in imgs)
        ch = sum(im.height for im in imgs) + 12 * (len(imgs) - 1)
        canvas = Image.new('L', (cw, ch), 255)
        y = 0
        for im in imgs:
            canvas.paste(im, (0, y))
            y += im.height + 12
        out = os.path.join(out_dir, plan['name'])
        canvas.convert('RGB').save(out, quality=85)
        # QA: 大きな空白帯 (切り出し過剰/ページ跨ぎ失敗の兆候)
        a = np.array(canvas)
        rows = (a < 140).sum(axis=1) >= 8
        best = run_len = 0
        for r in rows[10:-10]:
            run_len = run_len + 1 if not r else 0
            best = max(best, run_len)
        results.append({'q': q, 'name': plan['name'],
                        'pages': [sg[0] for sg in plan['segments']],
                        'w': cw, 'h': ch, 'size': os.path.getsize(out),
                        'max_gap_px': int(best)})
    return results


def crop_questions(page_pngs, starts, out_dir, dpi, last_page=None, page_sizes=None):
    """開始位置リストから問題画像を切り出す (従来互換ラッパー)"""
    if page_sizes is None:
        page_sizes = []
        for path in page_pngs:
            with Image.open(path) as im:
                page_sizes.append((im.width * 72 / dpi, im.height * 72 / dpi))
    plans = compute_segments(starts, page_sizes, last_page)
    for plan in plans:
        plan['name'] = f"q{plan['q']:02d}.jpg"
    return crop_plans(page_pngs, plans, out_dir, dpi)


def main():
    ap = argparse.ArgumentParser(description='問題PDF+解答PDF -> CBT模試データ')
    ap.add_argument('--qs', required=True)
    ap.add_argument('--ans', help='解答PDF (解説付きPDFの場合は省略可)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', required=True)
    ap.add_argument('--questions', type=int, help='問題数 (省略時は解答PDFから推定)')
    ap.add_argument('--minutes', type=int)
    ap.add_argument('--pass-score', type=int)
    ap.add_argument('--source', default='')
    ap.add_argument('--field-names', help='分野コード->表示名 のJSON (任意)')
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--last-page', type=int,
                    help='最終問題が続く最終ページ (省略時は最終問題の開始ページまで)')
    ap.add_argument('--keep-pages', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    img_dir = os.path.join(args.out, 'images')
    os.makedirs(img_dir, exist_ok=True)
    work = os.path.join(args.out, '_pages')
    os.makedirs(work, exist_ok=True)

    if args.ans:
        answers, ans_style, ans_backend = parse_answers(args.ans)
    else:
        answers, ans_style, ans_backend = {}, 'none', 'none'
    expected = args.questions or (max(answers) if answers else None)
    print(f'answers parsed: {len(answers)} style={ans_style} via {ans_backend} '
          f'(expected questions: {expected})')

    page_pngs, render_backend = render_pages(args.qs, work, args.dpi)
    print(f'pages rendered: {len(page_pngs)} via {render_backend}')

    def try_detect(fn, label):
        """検出+連番部分列による誤検出除去。戻り値: (starts, problems)"""
        starts = fn()
        problems = validate(starts, expected)
        if problems and starts and expected:
            # 注意事項中の「問7まで」等の誤検出を除き、1..expected の連番部分列を拾う
            seq, want = [], 1
            for s in starts:
                if s['q'] == want:
                    seq.append(s)
                    want += 1
            if len(seq) == expected:
                print(f'{label} detection repaired: {len(starts)} -> {len(seq)} (誤検出を除去)')
                starts, problems = seq, []
        return starts, problems

    page_sizes = []
    for path in page_pngs:
        with Image.open(path) as im:
            page_sizes.append((im.width * 72 / args.dpi, im.height * 72 / args.dpi))

    # 解説付きPDFを先に判定する (交互型 -> 別冊型 -> 教科書型 -> 通常型の順)
    lines = get_lines(args.qs)
    det = detect_explanation(lines) if lines else None
    appendix = None if det else (detect_appendix_explanation(lines) if lines else None)
    textbook = None if (det or appendix) else \
        (detect_textbook_explanation(lines) if lines else None)
    exp_det = det or appendix or textbook
    # 解答PDF側が「(N) ─ 解答 X+解説」の別ファイル型かどうか
    ans_lines = get_lines(args.ans) if args.ans else None
    ans_exp = None
    if not exp_det and ans_lines:
        ans_exp = detect_answer_explanation(ans_lines)
    explanation_report = None
    ans_exp_plans = []
    if exp_det:
        mode = ('explanation' if det else
                'explanation-appendix' if appendix else 'explanation-textbook')
        starts = [dict(pair['start'], exp=bool(pair['exp']),
                       choices=exp_det['choices_by_q'].get(pair['start']['q']))
                  for pair in exp_det['pairs'] if pair['start']]
        problems = list(exp_det['problems'])
        # 問題数を明示指定していない限り、期待数は解説側の判定を優先する
        if not args.questions:
            expected = exp_det['max_q']
        if len(starts) != expected:
            problems.append(f'検出数 {len(starts)} != 期待 {expected}')
        if args.ans and args.ans != args.qs and answers:
            print('解説付きPDFとして判定したため、正解は解説側から取得しました'
                  '(解答PDFの正解は不足分のみ補います)')
        answers = {**{q: a for q, a in answers.items() if q <= exp_det['max_q']},
                   **exp_det['answers']}
        ans_style = mode
        plans = (compute_explanation_segments(exp_det, page_sizes, args.last_page, lines)
                 if det else
                 compute_appendix_segments(exp_det, page_sizes, args.last_page, lines)
                 if appendix else
                 compute_textbook_segments(exp_det, page_sizes, args.last_page, lines))
        print(f'{mode} mode: {len(starts)} questions, '
              f"{sum(1 for pair in exp_det['pairs'] if pair['exp'])} explanations, "
              f"answers {len(exp_det['answers'])}, problems: {problems}")
    else:
        if ans_exp:
            answers = {**answers, **ans_exp['answers']}
            ans_style = 'explanation-answer-file'
            if not args.questions:
                expected = ans_exp['max_q']
        starts, problems = try_detect(lambda: detect_text(args.qs), 'text')
        mode = 'text'
        if problems:
            print(f'text detection problems: {problems} -> PDFium文字検出にフォールバック')
            starts, problems = try_detect(lambda: detect_text_pdfium(args.qs), 'text-pdfium')
            mode = 'text-pdfium'
        if problems and ans_exp and lines:
            # 問題ヘッダが「(N)」形式の教材は、別ファイル型の相手として拾う
            paren_starts, paren_problems = try_detect(
                lambda: detect_paren_starts(lines), 'paren')
            if not paren_problems or len(paren_starts or []) > len(starts or []):
                starts, problems, mode = paren_starts, paren_problems, 'paren'
        if problems:
            print(f'detection problems: {problems} -> OCRにフォールバック')
            starts = detect_ocr(page_pngs, args.dpi)
            mode = 'ocr'
            problems = validate(starts, expected)
        if starts and lines and looks_like_answer_table(lines, starts):
            problems.append('問題PDF側が解答表の可能性があります。'
                            '問題PDFと解答PDFを取り違えていないか確認してください')
        plans = compute_segments(starts, page_sizes, args.last_page) if starts else []
        if ans_exp and starts:
            exp_qs = {e['q'] for e in ans_exp['entries']}
            start_qs = {s_['q'] for s_ in starts}
            for s_ in starts:
                s_['exp'] = s_['q'] in exp_qs
            orphans = sorted(exp_qs - start_qs)
            if orphans:
                problems.append(f"解説に対応する問題が見つからない: 問{', 問'.join(map(str, orphans))}")
            no_exp = [s_['q'] for s_ in starts if not s_['exp']]
            if no_exp:
                problems.append(f"解説が見つからない問題: 問{', 問'.join(map(str, no_exp))}")
            problems.extend(ans_exp['problems'])
            ans_page_sizes = []
            ans_work = os.path.join(args.out, '_ans_pages')
            os.makedirs(ans_work, exist_ok=True)
            ans_pngs, _ = render_pages(args.ans, ans_work, args.dpi)
            for path in ans_pngs:
                with Image.open(path) as im:
                    ans_page_sizes.append((im.width * 72 / args.dpi,
                                           im.height * 72 / args.dpi))
            ans_exp_plans = [plan for plan in compute_answer_explanation_segments(
                ans_exp, ans_page_sizes, None, ans_lines) if plan['q'] in start_qs]
            ans_exp_crop_input = [{'q': plan['q'], 'name': f"e{plan['q']:02d}.jpg",
                                   'segments': plan['exp_segments']}
                                  for plan in ans_exp_plans]
            ans_exp_crops = crop_plans(ans_pngs, ans_exp_crop_input, img_dir, args.dpi)
            if not args.keep_pages:
                for f in ans_pngs:
                    os.remove(f)
                os.rmdir(ans_work)
            explanation_report = {
                'kind': 'answer-file',
                'detected': len(ans_exp_plans),
                'missing_answers': ans_exp['missing_answers'],
                'empty_exp_crops': [c['q'] for c in ans_exp_crops if 'error' in c],
                'ans_exp_crops': ans_exp_crops,
            }
            print(f"explanation-answer-file mode: {len(ans_exp_plans)} explanations")
    print(f'detection mode: {mode}, starts: {len(starts) if starts else 0}, problems: {problems}')
    if not starts:
        print('問題開始位置を検出できませんでした。'
              '問題PDFと解答PDFを取り違えていないか確認してください', file=sys.stderr)
        sys.exit(1)
    if not args.ans and not exp_det:
        print('解答PDFが指定されておらず、この問題PDFは解説付き形式'
              '(問題と解説が交互/後半に解答・解説) としても判定できませんでした。'
              '解説なしの問題PDFの場合は --ans で解答PDFを指定してください',
              file=sys.stderr)
        sys.exit(1)

    crop_input = []
    for plan in plans:
        crop_input.append({'q': plan['q'], 'name': f"q{plan['q']:02d}.jpg",
                           'segments': plan['segments']})
        if plan.get('exp_segments'):
            crop_input.append({'q': plan['q'], 'name': f"e{plan['q']:02d}.jpg",
                               'segments': plan['exp_segments']})
    all_crops = crop_plans(page_pngs, crop_input, img_dir, args.dpi)
    crops = [c for c in all_crops if c['name'].startswith('q')]
    exp_crops = [c for c in all_crops if c['name'].startswith('e')]
    if exp_det:
        explanation_report = {
            'kind': exp_det.get('kind') or 'interleaved',
            'detected': sum(1 for pair in exp_det['pairs'] if pair['exp']),
            'missing_answers': exp_det['missing_answers'],
            'empty_exp_crops': [c['q'] for c in exp_crops if 'error' in c],
        }
    elif explanation_report is not None:
        exp_crops = explanation_report.pop('ans_exp_crops')
    starts_by_q = {s['q']: s for s in starts}
    field_names = json.loads(args.field_names) if args.field_names else {}
    questions, missing_ans = [], []
    for c in crops:
        q = c['q']
        entry = {'q': q, 'img': f'images/q{q:02d}.jpg'}
        s = starts_by_q.get(q) or {}
        if s.get('exp'):
            entry['exp'] = f'images/e{q:02d}.jpg'
        if s.get('choices'):
            entry['choices'] = s['choices']
        elif q in answers and answers[q].get('choices'):
            entry['choices'] = answers[q]['choices']
        if q in answers:
            entry['answer'] = answers[q]['answer']
            f = answers[q]['field']
            if f:
                entry['field'] = f.translate(str.maketrans('ＴＭＳ', 'TMS'))
                if f in field_names:
                    entry['fieldName'] = field_names[f]
        else:
            missing_ans.append(q)
        questions.append(entry)

    data = {'exam': {'title': args.title, 'source': args.source,
                     'full': {'questions': expected, 'minutes': args.minutes,
                              'passScore': args.pass_score}},
            'questions': questions}
    with open(os.path.join(args.out, 'questions.json'), 'w', encoding='utf-8') as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)

    gap_flagged = [c['q'] for c in crops if c.get('max_gap_px', 0) > 200]
    report = {'mode': mode, 'render_backend': render_backend,
              'answer_style': ans_style, 'answer_backend': ans_backend,
              'expected': expected, 'detected': len(starts),
              'problems': problems, 'answers_parsed': len(answers),
              'missing_answers': missing_ans, 'gap_flagged': gap_flagged,
              'explanation': explanation_report,
              'starts': starts, 'crops': crops, 'exp_crops': exp_crops}
    with open(os.path.join(args.out, 'report.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(f'crops: {len(crops)}, exp crops: {len(exp_crops)}, '
          f'gap flagged: {gap_flagged}, missing answers: {missing_ans}')
    print(f'written: {args.out}/questions.json, report.json')
    if not args.keep_pages:
        for f in page_pngs:
            os.remove(f)
        os.rmdir(work)


if __name__ == '__main__':
    main()
