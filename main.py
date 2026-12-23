import os, sys, json, time, multiprocessing
from pathlib import Path
import engine

def child():
    if sys.stdout is None and os.name=='nt':
        import msvcrt, ctypes
        get=ctypes.windll.kernel32.GetStdHandle
        get.restype=ctypes.c_void_p
        sys.stdout=sys.stderr=os.fdopen(msvcrt.open_osfhandle(get(-11),os.O_WRONLY),'w',encoding='utf-8',buffering=1)
    if sys.argv[1]=='--discover':
        print('DEVICES '+json.dumps(engine.discover()),flush=True)
        return
    device=json.loads(sys.argv[2])
    engine.worker(device,sys.argv[3],sys.argv[4],sys.argv[1]=='--benchmark',sys.argv[5] if len(sys.argv)>5 else '')

if __name__=='__main__':
    multiprocessing.freeze_support()
    if len(sys.argv)>1 and sys.argv[1] in ('--discover','--worker','--benchmark'):
        child()
        sys.exit()

from PySide6.QtWidgets import (QApplication,QWidget,QFrame,QLabel,QPushButton,QLineEdit,
    QHBoxLayout,QVBoxLayout,QScrollArea,QPlainTextEdit,QDialog,QButtonGroup,QMessageBox)
from PySide6.QtGui import QColor,QPainter,QPainterPath,QLinearGradient,QPen,QFont,QIcon,QPixmap
from PySide6.QtCore import Qt,QTimer,QProcess,QSettings,QPointF,QRectF

from main_widgets import layout,label,panel,rate,NAVY,INK,PURPLE,GRAY,WHITE,MINT
from dashboards import dashboard
from PySide6.QtWidgets import QStackedWidget

def mark():
    return QPixmap(str(Path(__file__).with_name("icon.png")))

class Toggle(QPushButton):
    def __init__(self,on):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(on)
        self.setFixedSize(44,26)
        self.setCursor(Qt.PointingHandCursor)
    def paintEvent(self,e):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(PURPLE if self.isChecked() else '#c6cada'))
        p.drawRoundedRect(1,1,42,24,12,12)
        p.setBrush(QColor(WHITE))
        p.drawEllipse(22 if self.isChecked() else 4,4,18,18)
        if self.hasFocus():
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(NAVY),2))
            p.drawRoundedRect(1,1,42,24,12,12)

class Graph(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(98)
        self.points=[0]*61
    def paintEvent(self,e):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w,h=self.width()-10,self.height()-30
        p.setPen(QColor('#343550'))
        for i in range(4):p.drawLine(4,6+i*h//3,w+4,6+i*h//3)
        path=QPainterPath()
        mx=max(1,max(self.points))
        for i,v in enumerate(self.points):
            x,y=4+w*i/60,6+h-h*v/mx
            (path.lineTo if i else path.moveTo)(x,y)
        p.setPen(QPen(QColor(MINT),2.3))
        p.drawPath(path)
        path.lineTo(w+4,h+6)
        path.lineTo(4,h+6)
        g=QLinearGradient(0,0,0,h+6)
        g.setColorAt(0,QColor(75,231,200,90))
        g.setColorAt(1,QColor(75,231,200,0))
        p.fillPath(path,g)
        p.setBrush(QColor(MINT))
        p.drawEllipse(QPointF(x,y),3,3)
        p.setPen(QColor('#a5a8c5'))
        for i,t in enumerate(['60s','45s','30s','15s','Now']):
            p.drawText(int(i*(w-24)/4)+2,h+26,t)

def command(proc,args):
    proc.setProcessChannelMode(QProcess.MergedChannels)
    proc.start(sys.executable,([] if getattr(sys,'frozen',False) else [str(Path(__file__).resolve())])+args)

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Shbeeb Miner')
        self.setWindowIcon(QIcon(mark()))
        self.resize(1030,790)
        self.setMinimumSize(890,640)
        self.setStyleSheet('''
        Window {background:#f2f3f9}
        QPushButton {background:#eceef7;color:#515773;font-size:14px;font-weight:600;border:none;border-radius:9px;padding:9px 15px}
        QPushButton:hover {background:#e2defa}
        QPushButton:checked {background:white;color:#5d37dc}
        QPushButton:focus,QLineEdit:focus {border:2px solid #9376ff}
        QLineEdit {border:1px solid #dcdfea;background:#fafbff;border-radius:9px;padding:12px;color:#232645;font-size:14px;selection-background-color:#6844eb}
        QScrollArea {border:none;background:transparent}
        QScrollBar:vertical {background:#f4f4fa;width:8px}
        QScrollBar::handle:vertical {background:#cccde1;border-radius:4px;min-height:22px}
        ''')
        self.settings=QSettings('Shbeeb','MinerDesktop')
        self.rows=[]
        self.active=False
        self.started=None
        self.log=QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(800)
        self.log.setStyleSheet('background:#171931;color:#e0e6ff;padding:12px')
        outer=layout(self,pad=24,gap=16)
        top=layout(h=True)
        logo=QLabel()
        logo.setPixmap(mark().scaled(50,50,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        top.addWidget(logo)
        top.addWidget(label('Shbeeb Miner',24,INK,750))
        top.addStretch()
        self.status=label('●   Idle',14,GRAY,600)
        top.addWidget(self.status)
        top.addSpacing(9)
        self.start=QPushButton('▶   Start mining')
        self.start.setCursor(Qt.PointingHandCursor)
        self.start.setFixedSize(170,46)
        self.start.clicked.connect(self.toggle)
        top.addWidget(self.start)
        outer.addLayout(top)
        self.pages=QStackedWidget()
        self.tabs=QButtonGroup(self)
        nav=panel('#e5e7f2',13)
        strip=layout(nav,True,4,4)
        for index,title in enumerate(('Miner','Network','My Miners')):
            button=QPushButton(title)
            button.setCheckable(True)
            button.setChecked(index==0)
            button.setCursor(Qt.PointingHandCursor)
            self.tabs.addButton(button,index)
            strip.addWidget(button)
        outer.addWidget(nav)
        outer.addWidget(self.pages,1)
        miner=QWidget()
        self.pages.addWidget(miner)
        outer=layout(miner,gap=16)
        mid=layout(h=True,gap=18)
        outer.addLayout(mid)
        hero=panel(NAVY)
        hero.setFixedHeight(304)
        mid.addWidget(hero,6)
        box=layout(hero,pad=23,gap=7)
        line=layout(h=True)
        line.addWidget(label('Local hashrate',15,'#c3c6df',600))
        line.addStretch()
        self.clock=label('00:00:00',14,'#cccee3')
        line.addWidget(self.clock)
        box.addLayout(line)
        self.total=label('0 H/s',38,WHITE,700)
        box.addWidget(self.total)
        self.chart=Graph()
        box.addWidget(self.chart,1)
        stats=layout(h=True)
        self.values=[]
        for name in ('Accepted','Rejected','Blocks'):
            col=layout(gap=2)
            col.addWidget(label(name,13,'#b8bad3'))
            self.values.append(label('0',20,WHITE,650))
            col.addWidget(self.values[-1])
            stats.addLayout(col,1)
        box.addLayout(stats)
        config=panel()
        mid.addWidget(config,5)
        box=layout(config,pad=21,gap=9)
        line=layout(h=True)
        line.addWidget(label('Shbeeb Pool',19,INK,700))
        line.addStretch()
        line.addWidget(label('shbeebpool.com',13,GRAY))
        box.addLayout(line)
        box.addStretch()
        box.addWidget(label('SHBC payout address',14,INK,600))
        self.addr=QLineEdit(self.settings.value('wallet',''))
        self.addr.setPlaceholderText('Paste your shb1… address')
        self.addr.setClearButtonEnabled(True)
        self.addr.setMaxLength(100)
        self.addr.textChanged.connect(self.refresh)
        box.addWidget(self.addr)
        self.tip=label('',12,'#c14350')
        box.addWidget(self.tip)
        box.addWidget(label('Worker name (optional)',14,INK,600))
        self.worker=QLineEdit(self.settings.value('worker',''))
        self.worker.setPlaceholderText('e.g. kitchen-pc (shown on the pool)')
        self.worker.setClearButtonEnabled(True)
        self.worker.setMaxLength(16)
        box.addWidget(self.worker)
        box.addWidget(label('Mining mode',14,INK,600))
        seg=panel('#eceef7',11)
        buttons=layout(seg,True,4,3)
        self.group=QButtonGroup(self)
        for name in ['Public','Solo']:
            b=QPushButton(name)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.group.addButton(b)
            buttons.addWidget(b)
            b.setChecked(self.settings.value('mode','public')==name.lower())
        box.addWidget(seg)
        self.hint=label('',13,GRAY)
        box.addWidget(self.hint)
        self.group.buttonClicked.connect(self.refresh)
        devices=panel()
        outer.addWidget(devices,1)
        box=layout(devices,pad=20,gap=9)
        line=layout(h=True)
        line.addWidget(label('Mining devices',19,INK,700))
        self.count=label('Detecting hardware…',13,GRAY)
        line.addWidget(self.count)
        line.addStretch()
        logs=QPushButton('Activity log')
        logs.clicked.connect(self.logs)
        line.addWidget(logs)
        box.addLayout(line)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        content=QWidget()
        content.setStyleSheet('background:white')
        self.listing=layout(content,gap=0)
        self.listing.setAlignment(Qt.AlignTop)
        scroll.setWidget(content)
        box.addWidget(scroll,1)
        self.note=label('Super Miner runs on GeForce RTX 30, 40 and 50 series and Apple M chips. Other devices use Standard.',13,GRAY)
        outer.addWidget(self.note)
        self.refresh()
        self.network=dashboard(self,False)
        self.miners=dashboard(self,True)
        self.pages.addWidget(self.network)
        self.pages.addWidget(self.miners)
        self.tabs.idClicked.connect(self.pages.setCurrentIndex)
        self.pages.currentChanged.connect(self.change_page)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000)
        self.probe=QProcess(self)
        self.probe.finished.connect(self.found)
        command(self.probe,['--discover'])
    def change_page(self,index):
        self.tabs.button(index).setFocus()
        self.start.setVisible(index==0 or self.active)
        if index:
            self.pages.currentWidget().poll()

    def logs(self):
        dialog=QDialog(self)
        dialog.setWindowTitle('Miner activity')
        dialog.resize(780,450)
        layout(dialog,pad=10).addWidget(self.log)
        dialog.exec()
        self.log.setParent(None)

    def found(self):
        lines=bytes(self.probe.readAll()).decode(errors='replace').splitlines()
        for s in lines:
            if not s.startswith('DEVICES '):
                self.log.appendPlainText(s)
                continue
            for d in json.loads(s[8:]):
                cpu=d['backend']=='cpu'
                tag=('CPU' if cpu else 'GPU')+' '+str(sum((r['device']['backend']=='cpu')==cpu for r in self.rows)+1)
                row=panel(WHITE,0)
                row.setFixedHeight(78)
                line=layout(row,True,0,14)
                chip=label(tag,13,PURPLE if not cpu else '#117260',700)
                chip.setStyleSheet(chip.styleSheet()+(';background:#eeeaff;' if not cpu else ';background:#def6f0;')+'border-radius:9px')
                chip.setFixedSize(65,39)
                chip.setAlignment(Qt.AlignCenter)
                line.addWidget(chip)
                col=layout(gap=4)
                col.setAlignment(Qt.AlignVCenter)
                name=label(d['name'],15,INK,650)
                name.setToolTip(d['name'])
                name.setMinimumWidth(0)
                name.setSizePolicy(name.sizePolicy().Policy.Ignored,name.sizePolicy().Policy.Preferred)
                col.addWidget(name)
                meta={'super':'Super Miner  ·  CUDA','metal':'Super Miner  ·  Metal','opencl':'Standard  ·  OpenCL','mps':'Standard  ·  Metal','cuda':'Standard  ·  CUDA','cpu':f"Standard  ·  {len(d.get('cores',[]))} threads"}
                detail=label(meta[d['backend']],13,GRAY)
                col.addWidget(detail)
                line.addLayout(col,1)
                speed=label('0 H/s',15,INK,650)
                state=label('',13,GRAY)
                state.setFixedWidth(104)
                line.addWidget(speed)
                line.addSpacing(22)
                line.addWidget(state)
                key=f"enabled/{d['backend']}{d['index']}/{d['name']}"
                switch=Toggle(self.settings.value(key,not cpu or not self.rows,type=bool))
                switch.setAccessibleName('Enable '+tag+' '+d['name'])
                line.addWidget(switch)
                r=dict(device=d,detail=detail,description=detail.text(),switch=switch,state=state,speed=speed,proc=None,key=key,tag=tag,stats={},past=[0]*3)
                self.rows.append(r)
                switch.toggled.connect(lambda on,r=r:self.select(r,on))
                self.listing.addWidget(row)
        if not self.rows:self.count.setText('Detection failed. See activity log.')
        self.refresh()

    def select(self,r,on):
        self.settings.setValue(r['key'],on)
        if self.active:
            if on:self.run(r)
            else:self.stop_one(r)
            if not any(t['switch'].isChecked() for t in self.rows):self.stop()
        self.refresh()

    def refresh(self,*args):
        valid=engine.valid(self.addr.text().strip())
        self.tip.setText('Check the SHBC address and checksum.' if self.addr.text().strip() and not valid else '')
        self.mode=self.group.checkedButton().text().lower()
        self.hint.setText('Share rewards based on contributed work.' if self.mode=='public' else 'Earn rewards only for blocks you find.')
        n=sum(r['switch'].isChecked() for r in self.rows)
        if self.rows:self.count.setText(f'{n} of {len(self.rows)} selected')
        for r in self.rows:
            if not r['proc'] and r['state'].text()!='Failed':
                r['state'].setText('Ready' if r['switch'].isChecked() else 'Off')
        self.start.setVisible(self.pages.currentIndex()==0 or self.active)
        self.start.setEnabled(self.active or bool(n and valid))
        self.start.setText('■   Stop mining' if self.active else '▶   Start mining')
        self.start.setStyleSheet('QPushButton{color:white;background:'+('#c33e59' if self.active else PURPLE)+';border-radius:12px;font-size:15px} QPushButton:disabled{background:#dcddeb;color:#646982} QPushButton:hover:enabled{border:2px solid #afa0fa}')
        self.addr.setEnabled(not self.active)
        self.worker.setEnabled(not self.active)
        for b in self.group.buttons():b.setEnabled(not self.active)

    def toggle(self):
        if self.active:
            self.stop()
            return
        self.address=self.addr.text().strip().lower()
        if not engine.valid(self.address):return
        self.settings.setValue('wallet',self.address)
        self.settings.setValue('worker',self.worker.text().strip())
        self.label=engine.worker_label(self.worker.text())
        self.settings.setValue('mode',self.mode)
        self.started=time.monotonic()
        self.active=True
        self.chart.points=[0]*61
        self.status.setText('●   Starting')
        for r in self.rows:
            r.update(stats={},past=[0]*3)
            r['state'].setText('')
            if r['switch'].isChecked():self.run(r)
        self.refresh()

    def run(self,r):
        if r['proc']:return
        proc=QProcess(self)
        r.update(proc=proc,stats={},buf='',last=0)
        r['state'].setText('Starting')
        proc.readyReadStandardOutput.connect(lambda:self.read(r,proc))
        proc.finished.connect(lambda:self.finished(r,proc))
        proc.errorOccurred.connect(lambda err:self.finished(r,proc) if err==QProcess.FailedToStart else None)
        command(proc,['--worker',json.dumps(r['device']),self.address,self.mode,self.label])

    def read(self,r,proc):
        if r['proc'] is not proc:return
        lines=(r['buf']+bytes(proc.readAllStandardOutput()).decode(errors='replace')).split('\n')
        r['buf']=lines.pop()
        for s in lines:
            s=s.strip()
            if s.startswith('STATS '):
                r['stats']=json.loads(s[6:])
                r['last']=time.monotonic()
                r['state'].setText('Mining')
            elif s:
                self.log.appendPlainText(time.strftime('%H:%M:%S')+'  '+r['tag']+'  '+s.replace(self.address,'[wallet]'))
                if 'pool unreachable' in s:r['state'].setText('Retrying')
                elif 'mining in the pool' in s:r['state'].setText('Connecting')

    def finished(self,r,proc):
        if r['proc'] is not proc:return
        self.read(r,proc)
        self.stop_one(r)
        r['state'].setText('Failed')
        self.log.appendPlainText(r['tag']+' stopped unexpectedly.')
        if not any(t['proc'] for t in self.rows):
            self.stop()
            self.status.setText('●   Check activity log')

    def stop_one(self,r):
        proc=r['proc']
        r['proc']=None
        if proc:
            if proc.state()!=QProcess.NotRunning:
                proc.kill()
                proc.waitForFinished(3000)
            proc.deleteLater()
        for i,key in enumerate(('shares','rejected','blocks')):r['past'][i]+=r['stats'].get(key,0)
        r['stats']={}
        r['detail'].setText(r['description'])
        r['speed'].setText('0 H/s')
        if r['state'].text()!='Failed' or not r['switch'].isChecked():r['state'].setText('Off')

    def stop(self):
        self.active=False
        for r in self.rows:self.stop_one(r)
        self.total.setText('0 H/s')
        self.status.setText('●   Idle')
        self.refresh()
        self.tick()

    def tick(self):
        total=0
        now=time.monotonic()
        if self.active:
            elapsed=int(now-self.started)
            self.clock.setText(f'{elapsed//3600:02}:{elapsed//60%60:02}:{elapsed%60:02}')
            for r in self.rows:
                if not r['proc']:continue
                if r['state'].text()=='Mining' and now-r['last']>12:r['state'].setText('Waiting')
                value=r['stats'].get('hashrate',0) if r['state'].text()=='Mining' else 0
                expected=r['stats'].get('guesses_per_share')
                detail=r['description']
                if value and expected:
                    seconds=expected/value
                    interval=f'{seconds:.1f}s' if seconds<60 else f'{seconds/60:.1f} min'
                    detail+=f'  ·  Avg. {interval} per share'
                r['detail'].setText(detail)
                total+=value
                r['speed'].setText(rate(value))
            states=[r['state'].text() for r in self.rows]
            self.status.setText('●   '+('Check activity log' if 'Failed' in states else 'Mining' if total else 'Retrying' if 'Retrying' in states else 'Connecting'))
            self.total.setText(rate(total))
            self.chart.points=self.chart.points[1:]+[total]
            self.chart.update()
        for i,key in enumerate(('shares','rejected','blocks')):
            self.values[i].setText(f"{sum(r['past'][i]+r['stats'].get(key,0) for r in self.rows):,}")

    def closeEvent(self,event):
        self.stop()
        if self.probe.state()!=QProcess.NotRunning:
            self.probe.kill()
            self.probe.waitForFinished()
        event.accept()

if __name__=='__main__':
    app=QApplication(sys.argv)
    app.setStyle('Fusion')
    window=Window()
    window.show()
    sys.exit(app.exec())
