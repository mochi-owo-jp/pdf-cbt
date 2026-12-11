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
        tp = page.get_textpage()
        chars = []
        for i in range(tp.count_chars()):
            ch = tp.get_text_range(i, 1)
            if not ch or ch in '\r\n':
                continue
            left, bottom, right, top = tp.get_charbox(i)  # pt、原点は左下
            chars.append({'ch': ch, 'x': left, 'x2': right, 'y': ph - top})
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


def crop_questions(page_pngs, starts, out_dir, dpi, last_page=None):
    """開始位置リストから問題画像を切り出す。既存APパイプラインの汎用化版。
    定数はページサイズ比 (AP実績: 200dpi, 1432x2026px での値を換算)。"""
    scale = dpi / 72.0
    pages = {}

    def page_img(p):
        if p not in pages:
            pages[p] = Image.open(page_pngs[p - 1]).convert('L')
        return pages[p]

    results = []
    for i, s in enumerate(starts):
        q, p = s['q'], s['page']
        im0 = page_img(p)
        W, H = im0.size
        x0 = int(W * 0.063)              # AP: 90/1432
        footer_y = int(H * 0.933)        # AP: 1890/2026 (ページ番号行の上)
        top_margin = int(16 * dpi / 200)
        # 継続ページの上端 (ヘッダ行の下)。宅建のように問題ヘッダがページ上端
        # 近く (18.5pt) にある試験では固定値だと本文を切るため、検出した
        # ヘッダの最上位位置に合わせて下げる (従来対象では従来値のまま)
        head_y = min(int(120 * dpi / 200),
                     max(0, int(min(t['y_pt'] for t in starts) * scale) - top_margin))
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        y0 = max(0, int(s['y_pt'] * scale) - top_margin)
        segments = []
        if nxt and nxt['page'] == p:
            segments.append((p, y0, int(nxt['y_pt'] * scale) - int(20 * dpi / 200)))
        else:
            segments.append((p, y0, footer_y))
            if nxt:
                cp = p + 1
                while cp < nxt['page']:
                    segments.append((cp, head_y, footer_y))
                    cp += 1
                if cp == nxt['page']:
                    segments.append((cp, head_y,
                                     int(nxt['y_pt'] * scale) - int(20 * dpi / 200)))
            elif last_page and last_page > p:
                # 最終問題が次ページ以降に続く場合 (--last-page 指定時のみ。
                # 既定では正解表等の後続ページを巻き込まないよう開始ページで止める)
                for cp in range(p + 1, min(last_page, len(page_pngs)) + 1):
                    segments.append((cp, head_y, footer_y))
        imgs = []
        for pg, a_, b_ in segments:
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
            results.append({'q': q, 'error': 'empty crop'})
            continue
        cw = max(im.width for im in imgs)
        ch = sum(im.height for im in imgs) + 12 * (len(imgs) - 1)
        canvas = Image.new('L', (cw, ch), 255)
        y = 0
        for im in imgs:
            canvas.paste(im, (0, y))
            y += im.height + 12
        out = os.path.join(out_dir, f'q{q:02d}.jpg')
        canvas.convert('RGB').save(out, quality=85)
        # QA: 大きな空白帯 (切り出し過剰/ページ跨ぎ失敗の兆候)
        a = np.array(canvas)
        rows = (a < 140).sum(axis=1) >= 8
        best = run_len = 0
        for r in rows[10:-10]:
            run_len = run_len + 1 if not r else 0
            best = max(best, run_len)
        results.append({'q': q, 'pages': [sg[0] for sg in segments],
                        'w': cw, 'h': ch, 'size': os.path.getsize(out),
                        'max_gap_px': int(best)})
    return results


def main():
    ap = argparse.ArgumentParser(description='問題PDF+解答PDF -> CBT模試データ')
    ap.add_argument('--qs', required=True)
    ap.add_argument('--ans', required=True)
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

    answers, ans_style, ans_backend = parse_answers(args.ans)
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

    starts, problems = try_detect(lambda: detect_text(args.qs), 'text')
    mode = 'text'
    if problems:
        print(f'text detection problems: {problems} -> PDFium文字検出にフォールバック')
        starts, problems = try_detect(lambda: detect_text_pdfium(args.qs), 'text-pdfium')
        mode = 'text-pdfium'
    if problems:
        print(f'text-pdfium detection problems: {problems} -> OCRにフォールバック')
        starts = detect_ocr(page_pngs, args.dpi)
        mode = 'ocr'
        problems = validate(starts, expected)
    print(f'detection mode: {mode}, starts: {len(starts) if starts else 0}, problems: {problems}')
    if not starts:
        print('問題開始位置を検出できませんでした', file=sys.stderr)
        sys.exit(1)

    crops = crop_questions(page_pngs, starts, img_dir, args.dpi, args.last_page)
    field_names = json.loads(args.field_names) if args.field_names else {}
    questions, missing_ans = [], []
    for c in crops:
        q = c['q']
        entry = {'q': q, 'img': f'images/q{q:02d}.jpg'}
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
              'starts': starts, 'crops': crops}
    with open(os.path.join(args.out, 'report.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(f'crops: {len(crops)}, gap flagged: {gap_flagged}, missing answers: {missing_ans}')
    print(f'written: {args.out}/questions.json, report.json')
    if not args.keep_pages:
        for f in page_pngs:
            os.remove(f)
        os.rmdir(work)


if __name__ == '__main__':
    main()
