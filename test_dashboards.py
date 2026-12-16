"""Read-only pool integration test using a publicly listed payout address."""
import os,time,json,urllib.request,ssl,certifi
os.environ['QT_QPA_PLATFORM']='offscreen'
from main import QApplication,Window
from dashboards import hardware
import engine

def wait_for(condition):
    end=time.monotonic()+15
    while not condition():
        app.processEvents()
        time.sleep(.025)
        assert time.monotonic()<end

app=QApplication([])
app.setStyle('Fusion')
w=Window()
w.show()
wait_for(lambda:w.rows)
assert hardware('rig-4090')=='RTX 4090'
assert hardware('rig-super0')=='GPU · Turbo'
assert hardware('alpha')=='Unknown'
w.addr.clear()
w.tabs.button(2).click()
assert w.miners.pending is None
w.tabs.button(1).click()
wait_for(lambda:w.network.updated)
app.processEvents()
w.grab().scaledToWidth(960).save('network.png')
ctx=ssl.create_default_context(cafile=certifi.where())
with urllib.request.urlopen(urllib.request.Request(engine.POOL+'/api/stats',headers={'User-Agent':'Shbeeb-Miner/3.0'}),context=ctx,timeout=10) as r:
    addr=json.load(r)['window'][0]['address']
w.tabs.button(0).click()
w.addr.setText(addr)
w.tabs.button(2).click()
wait_for(lambda:w.miners.updated)
print(w.miners.total.text(),w.miners.table.rowCount())
app.processEvents()
w.grab().scaledToWidth(960).save('miners.png')
w.miners.poll(True)
wait_for(lambda:len(w.miners.graph.samples)==2)
w.addr.clear()
assert not w.miners.graph.samples and not w.miners.table.rowCount()
w.close()
print('PASS dashboards')
