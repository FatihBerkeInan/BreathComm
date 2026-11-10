"""Deterministic protocol and durable recording, independent of the UI."""
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path

from breathcomm.config import DEFAULT_WORDS


def sequence(seed):
    rng = random.Random(seed)
    result, previous = [], None
    orders = []
    for round_number in range(1, 4):
        order = list(DEFAULT_WORDS)
        rng.shuffle(order)
        while order in orders or (previous and order[0] == previous):
            rng.shuffle(order)
        orders.append(order[:])
        for position, word in enumerate(order, 1):
            result.append(dict(round=round_number, position=position, word=word))
        previous = order[-1]
    return result


class Recording:
    header = ['source_time_s', 'session_time_s', 'phase', 'round', 'position',
              'word', 'template_id', 'breath', 'target', 'spiro_raw',
              'spiro_volume', 'ecg', 'resp_belt']

    def __init__(self, folder, meta, start):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.meta, self.start = meta, start
        self.header = list(type(self).header)
        if meta.get('acquisition', {}).get('spiro_signal') == 'sensor':
            self.header[self.header.index('spiro_volume')] = 'spiro_signal'
        if meta.get('source') == 'serial' and 'emg' in meta.get('acquisition', {}).get('columns', '').split(','):
            self.header[self.header.index('ecg')] = 'emg'
        self.ranges = []
        self.file = open(self.folder / 'samples.csv', 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.header)
        self.save_meta('recording')

    def save_meta(self, status):
        self.meta['status'] = status
        self.meta['ranges'] = self.ranges
        (self.folder / 'session.json').write_text(json.dumps(self.meta, indent=2))

    def write(self, rows, segments):
        for row in rows:
            t = float(row[0])
            if t < self.start:
                continue
            seg = next((s for s in reversed(segments) if s['start'] <= t < s['end']), None)
            if seg is None:
                continue
            tpl = seg.get('template')
            tau = t - seg.get('target_start', seg['start'])
            breath = next((b.index for b in tpl.breaths if b.start <= tau < b.start + b.duration), '') if tpl else ''
            self.writer.writerow([t, t-self.start, seg['phase'], seg.get('round', ''),
                seg.get('position', ''), seg.get('word', ''), tpl.template_id if tpl else '',
                breath, float(tpl.value(tau)) if tpl else '', *map(float, row[1:])])
        self.file.flush()

    def export(self, status):
        # Runtime exporter for the installed Python desktop app.
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.utils import get_column_letter
        self.file.flush()
        self.save_meta(status)
        wb = Workbook(write_only=True)

        def sheet(name, header):
            ws = wb.create_sheet(name)
            ws.freeze_panes = 'A2'
            for i, text in enumerate(header, 1):
                ws.column_dimensions[get_column_letter(i)].width = min(36, max(16, len(text)+3))
            cells = []
            for value in header:
                c = WriteOnlyCell(ws, value=value)
                c.font = Font(bold=True, color='FFFFFF')
                c.fill = PatternFill('solid', fgColor='183B56')
                cells.append(c)
            ws.append(cells)
            return ws

        ws = sheet('Session', ['field', 'value'])
        for k, v in self.meta.items():
            if k != 'ranges':
                ws.append([k, json.dumps(v) if isinstance(v, (list, dict)) else v])
        ws = sheet('Word order', ['round', 'position', 'word', 'template_id'])
        for item in self.meta['sequence']:
            ws.append([item['round'], item['position'], item['word'], self.meta['mapping'][item['word']]])
        header = ['phase', 'round', 'position', 'word', 'template_id', 'start_source_s',
                  'end_source_s', 'start_session_s', 'end_session_s', 'status']
        ws = sheet('Time ranges', header)
        for r in self.ranges:
            ws.append([r.get(k, '') for k in header])
        with open(self.folder / 'samples.csv', newline='') as f:
            reader = csv.reader(f)
            next(reader)
            ws = sheet('Samples 1', self.header)
            count, page = 1, 1
            for record in reader:
                if count >= 1048576:
                    page += 1
                    ws, count = sheet(f'Samples {page}', self.header), 1
                values = []
                for i, value in enumerate(record):
                    if i in (2, 5, 6):
                        values.append(value)
                    else:
                        try:
                            n = float(value)
                            values.append(n if math.isfinite(n) else None)
                        except ValueError:
                            values.append(None)
                ws.append(values)
                count += 1
        temporary = self.folder / 'recording.partial.xlsx'
        wb.save(temporary)
        temporary.replace(self.folder / 'recording.xlsx')
        return self.folder / 'recording.xlsx'

    def close(self):
        self.file.close()
