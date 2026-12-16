from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel,QFrame,QHBoxLayout,QVBoxLayout

NAVY='#181931'
INK='#1b2038'
PURPLE='#6844eb'
GRAY='#72788f'
WHITE='#ffffff'
MINT='#60e5c5'

def rate(n):
    for f,s in [(1e9,'GH/s'),(1e6,'MH/s'),(1e3,'kH/s')]:
        if n>=f:return f'{n/f:.2f} {s}'
    return f'{n:,.0f} H/s'

def layout(parent=None,h=False,pad=0,gap=12):
    box=(QHBoxLayout if h else QVBoxLayout)(parent)
    box.setContentsMargins(pad,pad,pad,pad)
    box.setSpacing(gap)
    return box

def label(t,size=14,color=INK,weight=500):
    w=QLabel(t)
    w.setTextFormat(Qt.PlainText)
    w.setStyleSheet(f'color:{color};font-size:{size}px;font-weight:{weight};background:transparent')
    return w

def panel(color=WHITE,r=18):
    w=QFrame()
    w.setObjectName('surface')
    w.setStyleSheet(f'QFrame#surface{{background:{color};border-radius:{r}px;}}')
    return w

