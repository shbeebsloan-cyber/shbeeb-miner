import json
import queue
import re
import ssl
import threading
import time
import urllib.request

import certifi
from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QLinearGradient, QPainterPath
from PySide6.QtWidgets import (QWidget, QTableWidget, QTableWidgetItem, QHeaderView,
                               QAbstractItemView, QPushButton)
import engine


def fetch(path, results):
    try:
        ctx = ssl.create_default_context(cafile=certifi.where())
        request = urllib.request.Request(engine.POOL+'/api/'+path, headers={'User-Agent':'Shbeeb-Miner/3.0','Accept':'application/json'})
        with urllib.request.urlopen(request, timeout=10, context=ctx) as response:
            results.put(json.load(response))
    except (OSError, ValueError, EOFError):
        results.put(None)


def hardware(name):
    model = re.search(r'(?i)(?:rtx[ _-]?)?((?:30|40|50)[6789]0(?:ti)?)(?!\d)', name)
    if model:
        return 'RTX '+model[1].upper()
    tag = re.search(r'(?i)(?:^|[-_])(cpu|super|metal|cuda|opencl|mps|gpu)\d*$', name)
    if tag:
        return {'cpu':'CPU','super':'GPU · Turbo','metal':'GPU · Turbo','cuda':'GPU · CUDA','opencl':'GPU · OpenCL',
                'mps':'GPU · Metal','gpu':'GPU'}[tag[1].lower()]
    return 'Unknown'


class History(QWidget):
    def __init__(self):
        super().__init__()
        self.samples = []
        self.setMinimumHeight(108)

    def add(self, value):
        now = time.monotonic()
        self.samples = [(t,v) for t,v in self.samples if now-t <= 900]
        self.samples.append((now,value))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w,h = self.width()-14,self.height()-34
        p.setPen(QColor('#343550'))
        for i in range(4):
            p.drawLine(7,7+i*h//3,w+7,7+i*h//3)
        p.setPen(QColor('#bbc0dd'))
        for i,s in enumerate(['15m ago','10m','5m','Now']):
            p.drawText(6+i*(w-30)//3,h+29,s)
        if not self.samples:
            return
        peak = max(1,max(v for _,v in self.samples))
        end = self.samples[-1][0]
        gradient = QLinearGradient(0,0,0,h+7)
        gradient.setColorAt(0,QColor(75,231,200,90))
        gradient.setColorAt(1,QColor(75,231,200,0))
        last = None
        for t,v in self.samples:
            point = QPointF(7+w*(1-(end-t)/900),7+h*(1-v/peak))
            if last and t-last[0] < 46:
                area = QPainterPath(last[1])
                area.lineTo(point)
                area.lineTo(point.x(),h+7)
                area.lineTo(last[1].x(),h+7)
                p.fillPath(area,gradient)
                p.setPen(QPen(QColor('#60e5c5'),2.4))
                p.drawLine(last[1],point)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor('#60e5c5'))
            p.drawEllipse(point,3,3)
            last = t,point


def dashboard(ui, miners):
    from main_widgets import layout, label, panel, rate, NAVY, WHITE, GRAY, INK
    page = QWidget()
    box = layout(page,gap=16)
    header = layout(h=True)
    title = label('My miners' if miners else 'Shbeeb network',21,INK,700)
    header.addWidget(title)
    header.addStretch()
    status = label('',13,GRAY)
    status.setMinimumWidth(260)
    status.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
    header.addWidget(status)
    refresh = QPushButton('Refresh')
    header.addWidget(refresh)
    box.addLayout(header)
    hero = panel(NAVY)
    hero.setFixedHeight(235)
    box.addWidget(hero)
    body = layout(hero,pad=21,gap=4)
    row = layout(h=True)
    row.addWidget(label('Address hashrate' if miners else 'Network hashrate',15,'#c3c6df',600))
    row.addStretch()
    info = label('',13,'#c3c6df')
    info.setMinimumWidth(230)
    info.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
    row.addWidget(info)
    body.addLayout(row)
    page.total = label('—',34,WHITE,700)
    body.addWidget(page.total)
    page.graph = History()
    page.graph.setToolTip('History starts at the first update. Each dot is a pool reading.')
    body.addWidget(page.graph,1)
    card = panel()
    box.addWidget(card,1)
    content = layout(card,pad=18,gap=8)
    caption = label('',17,INK,700)
    content.addWidget(caption)
    if miners:
        table = page.table = QTableWidget(0,6)
        table.setHorizontalHeaderLabels(['Worker','Device','Mode','Hashrate','Shares','Last share'])
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setShowGrid(False)
        table.setStyleSheet('QTableWidget{border:none;background:white;color:#232645;font-size:14px;selection-background-color:#eeeaff;selection-color:#5134bb} QHeaderView::section{background:#f3f4fa;color:#606781;border:none;padding:7px;font-weight:600}')
        table.verticalHeader().setDefaultSectionSize(38)
        content.addWidget(table,1)
        box.addWidget(label('10-minute pool estimates   ·   Remote devices inferred from names   ·   Updates every 30 seconds',13,GRAY))
    else:
        fields = []
        for names in [('Pool hashrate','Public','Solo'),('Pool miners','Block height','Difficulty')]:
            row = layout(h=True)
            for name in names:
                col = layout(gap=5)
                col.addWidget(label(name,14,GRAY))
                value = label('—',22,INK,700)
                fields.append(value)
                col.addWidget(value)
                row.addLayout(col,1)
            content.addLayout(row,1)
        box.addWidget(label('Source   ·   shbeebpool.com   ·   Updates every 30 seconds',13,GRAY))
    page.address = ''
    page.pending = None
    page.updated = ''
    page.due = 0

    def reset():
        page.pending = None
        page.address = ''
        page.updated = ''
        page.due = 0
        page.graph.samples.clear()
        page.graph.update()
        page.total.setText('—')
        info.clear()
        info.setToolTip('')
        status.clear()
        caption.setText('Workers' if miners else 'Shbeeb Pool')
        if miners:
            table.setRowCount(0)

    def render(data):
        if miners:
            if data['address'].lower() != page.address:
                raise ValueError()
            workers = sorted(data['workers'],key=lambda w:-w['hashrate'])
            total = data['hashrate']
            local = {engine.worker_name(r['device'],ui.worker.text()):r['device']['name'] for r in ui.rows}
            rows = []
            for worker in workers:
                name = worker['worker']
                age = max(0,int(time.time()-worker['last']))
                rows.append([name,local.get(name,hardware(name)),worker['mode'].title(),rate(worker['hashrate']),
                             str(worker['shares']),f'{age}s ago' if age<60 else f'{age//60}m ago'])
            caption.setText(f'Workers   ·   {len(rows)}' if rows else 'No shares in the last 10 minutes')
            table.setRowCount(len(rows))
            for i,row in enumerate(rows):
                for j,text in enumerate(row):
                    item = QTableWidgetItem(text)
                    item.setToolTip(text)
                    item.setTextAlignment(Qt.AlignCenter)
                    table.setItem(i,j,item)
        else:
            net,pool = data['network'],data['pool']
            total = net['hashrate']
            values = [rate(pool[k]) for k in ('hashrate','public_hashrate','solo_hashrate')]
            values.extend([str(pool['miners']),f"{net['height']:,}",f"{net['difficulty']:.4f}"])
            for field,value in zip(fields,values):
                field.setText(value)
            info.setText(f"Block {net['height']:,}")
        page.total.setText(rate(total))
        page.graph.add(total)
        page.graph.setToolTip('Peak   '+rate(max(v for _,v in page.graph.samples))+'   ·   '+str(len(page.graph.samples))+' readings in the last 15 minutes')

    def poll(force=False):
        if not page.isVisible() and not page.updated and page.pending is None:
            return
        if miners:
            address = ui.addr.text().strip()
            if not engine.valid(address):
                caption.setText('Enter a valid payout address on the Miner tab to see your workers.')
                refresh.setEnabled(False)
                return
            page.address = address.lower()
            info.setText(page.address[:12]+'…'+page.address[-8:])
            info.setToolTip(page.address)
        if page.pending is not None:
            try:
                data = page.pending.get_nowait()
            except queue.Empty:
                return
            page.pending = None
            refresh.setEnabled(True)
            try:
                render(data)
                page.updated = time.strftime('%H:%M:%S')
                status.setText('Updated '+page.updated)
            except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
                status.setText('Pool unavailable'+('   ·   Last update '+page.updated if page.updated else '   ·   Retrying'))
            page.due = time.monotonic()+30
        if force or time.monotonic() >= page.due:
            refresh.setEnabled(False)
            status.setText('Updating…')
            page.pending = queue.Queue()
            path = 'miner?address='+page.address if miners else 'stats'
            threading.Thread(target=fetch,args=(path,page.pending),daemon=True).start()

    reset()
    if miners:
        ui.addr.textChanged.connect(reset)
    refresh.clicked.connect(lambda:poll(True))
    timer = QTimer(page)
    timer.timeout.connect(poll)
    timer.start(400)
    page.poll = poll
    return page
